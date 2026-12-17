#!/usr/bin/env python3
"""
cmor_driver.py: Combined CMIP7 monthly processing script for ATM and LND realms.

Usage:
  python cmor_driver.py --realm atmos --tsdir
  python cmor_driver.py --realm land --tsdir

Preserves all comments and error handling from both atm_monthly.py and lnd_monthly.py.
"""

from __future__ import annotations
import os

# Must precede the numpy import. OpenBLAS otherwise starts one thread per core
# (128 on a NIRD login node) in this process and in every spawned worker, which
# exceeds the per-user process limit and kills the workers during import.
# Parallelism comes from --workers, so one thread each loses nothing.
# An explicit setting in the environment still wins.
for _var in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_var, "1")

import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed

from pathlib import Path
import logging
import re
import resource
from typing import Tuple
import sys
import time
from datetime import datetime, UTC
import glob
import json
from typing import Sequence

import numpy as np
import xarray as xr

# Load all possible cmip vars for this realm and this experiment
# The data_request_api is a CMIP7-specific Python package that is
# separate from CMOR itself but closely related to it.
# It produce lists of variables requested for each CMIP7 experiment
from data_request_api.query import data_request as dr
from data_request_api.content import dump_transformation as dt

from cmor import set_cur_dataset_attribute

from cmip7_prep.cmor_utils import (
    bounds_from_centers_1d,
    roll_for_monotonic_with_bounds,
    build_dataset_cfg,
    existing_fx_files,
)
from cmip7_prep.branch_time import branch_attributes
from cmip7_prep.data_version import checked_data_version
from cmip7_prep.include_patterns import (
    first_history_file_for_fx,
    get_include_patterns,
    patterns_for_variable,
)
from cmip7_prep.mapping_compat import Mapping
from cmip7_prep.mapping_ownership import (
    MappingOwnership,
    classify_mapping_ownership,
    load_mapping_catalog,
    mapping_owners,
)
from cmip7_prep.grids import (
    MODEL_RESOLUTIONS,
    CICE_GRID_VARS,
    cism_horizontal_dims,
    resolution_for,
)
from cmip7_prep.regrid import zonal_mean_on_pressure_grid, regrid_to_latlon_ds
from cmip7_prep.pipeline import (
    realize_regrid_prepare,
    open_native_for_cmip_vars,
    open_native_static,
    _collect_required_model_vars,
    _filename_contains_var,
)
from cmip7_prep.cmor_writer import CmorSession, cice_horizontal_coords
from cmip7_prep.mom6_static import ocean_fx_fields
from cmip7_prep.output_files import remove_superseded
from cmip7_prep.step_exit import NOTHING_TO_WRITE
from cmip7_prep.worker_lifetime import die_with_parent
from cmip7_prep.variable_selection import assemble_yaml_defined_cmip_vars
from cmip7_prep.time_windows import (
    YEARS_NEEDED,
    is_stamped_at_end,
    needs_years,
    select_years,
    year_windows,
)
from cmip7_prep.variable_ref import VariableRef

# The only logging configuration in the package: library modules attach
# handlers to their own loggers but leave the root config to the entry point.
#
# The process id is in the format because --workers runs variables in separate
# processes whose output is interleaved in one log.  Without it there is no way
# to tell which lines belong to the same variable.  A serial run has one id
# throughout, so it costs a little noise and nothing else.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(process)d] %(levelname)s %(name)s: %(message)s",
)

logger = logging.getLogger("cmip7_prep.cmor_driver")

# Result statuses that are neither a write nor a failure.  A variable with no
# input is reported, so the summary names what was lost, but does not count as
# an attempt: a frequency the case has nothing for stays a warning (exit 5).
# One already on disk counts as done.
NO_INPUT = "WARNING: no input files"
ALREADY_PRESENT = "present"

# Path for cmor tables.  CESM uses the same checkout: its CV already holds the
# NCAR institution and the CESM3 source.
TABLES_noresm = str(Path(__file__).parent.parent / "cmip7-cmor-tables")


REALM_YAML_MAP = {
    "noresm": {
        "atmos": "noresm_to_cmip7_atmos.yaml",
        "atmosChem": "noresm_to_cmip7_atmosChem.yaml",
        "aerosol": "noresm_to_cmip7_aerosol.yaml",
        "land": "noresm_to_cmip7_land.yaml",
        "seaIce": "noresm_to_cmip7_seaIce.yaml",
        "landIce": "noresm_to_cmip7_landIce.yaml",
    },
    "cesm": {
        "atmos": "cesm_to_cmip7_atmos.yaml",
        "atmosChem": "cesm_to_cmip7_atmosChem.yaml",
        "aerosol": "cesm_to_cmip7_aerosol.yaml",
        "land": "cesm_to_cmip7_land.yaml",
        "seaIce": "cesm_to_cmip7_seaIce.yaml",
        "landIce": "cesm_to_cmip7_landIce.yaml",
        "ocean": "cesm_to_cmip7_ocean.yaml",
        "ocnBgchem": "cesm_to_cmip7_ocnBgchem.yaml",
    },
}


# If CESM archives time series under a component directory, a realm has to be
# mapped to the component that wrote it.  Several realms share a component.
def parse_args():
    """Parse the command line, grouped so --help reads as four decisions."""
    parser = argparse.ArgumentParser(
        description="CMIP7 processing of model time series into CMORized output"
    )

    required = parser.add_argument_group("required arguments")
    required.add_argument(
        "--model",
        choices=["cesm", "noresm"],
        required=True,
        help="Model whose variable mappings to use",
    )
    required.add_argument(
        "--realm",
        choices=[
            "atmos",
            "aerosol",
            "atmosChem",
            "land",
            "ocean",
            "ocnBgchem",
            "seaIce",
            "landIce",
        ],
        required=True,
        help="Realm to process",
    )
    required.add_argument(
        "--frequency",
        type=str,
        required=True,
        choices=["mon", "day", "6hr", "3hr", "1hr", "yr", "fx"],
        help=(
            "Frequency of the data being translated. 'fx' writes the "
            "time-invariant variables, read from the first raw history file "
            "in --tsdir, and skips any already in --outdir unless --overwrite"
        ),
    )
    required.add_argument(
        "--tsdir",
        type=str,
        required=True,
        help=(
            "Directory of time series files to CMORize, as produced by "
            "gen_timeseries.py or another time series utility. With "
            "--frequency fx, the directory of raw history files instead"
        ),
    )
    required.add_argument(
        "--model-res",
        type=str,
        choices=list(MODEL_RESOLUTIONS),
        required=True,
        help=(
            "Model resolution, as named in data/<model>_grids.yaml. It selects "
            "the grid each realm's input is on and the grid label its output "
            "carries, so every realm needs it."
        ),
    )
    required.add_argument(
        "--experiment",
        type=str,
        required=True,
        help="CMIP7 experiment_id of the case",
    )
    required.add_argument(
        "--data-version",
        type=str,
        required=True,
        metavar="vYYYYMMDD",
        help=(
            "Edition of the dataset this output belongs to, as the date "
            "vYYYYMMDD. It is the <version> directory the DRS path ends "
            "in. Every "
            "invocation writing one dataset needs the same value, so a run "
            "split into year chunks is given it once and keeps it."
        ),
    )

    case = parser.add_argument_group("other properties of the case")

    case.add_argument(
        "--ocn-static-file",
        type=str,
        default=None,
        help=(
            "MOM6 static file supplying the ocean fx fields deptho, areacello "
            "and sftof, which come from nowhere else. Used for CESM with "
            "--realm ocean; ignored for other models and realms."
        ),
    )
    case.add_argument(
        "--ice-sheet",
        choices=["gris", "ais"],
        default=None,
        help=(
            "Ice sheet to process for the landIce realm: 'gris' (Greenland) or "
            "'ais' (Antarctica). Required when --realm landIce; ignored otherwise."
        ),
    )
    case.add_argument(
        "--variant-label",
        "--realization-initialization-physics-forcing",
        dest="variant_label",
        type=str,
        default="r1i1p1f1",
        metavar="rXiYpZfW",
        help=(
            "Ensemble member this output belongs to: realization, "
            "initialization, physics and forcing indices, e.g. r1i1p1f1. This "
            "is the CMIP variant_label, and appears in the output paths and "
            "file names. The longer spelling is accepted as an alias. "
            "(default: r1i1p1f1)"
        ),
    )

    case.add_argument(
        "--case-dir",
        type=str,
        default=None,
        help=(
            "Archived case root, holding atm/, lnd/, ice/, glc/ and ocn/, and "
            "the case directory as <case-dir>/<case name>/. The run's parent "
            "and the date it started from are read from env_run.xml there, as "
            "RUN_REFCASE and RUN_REFDATE, and written to the output as the "
            "branch attributes. A startup run has no parent, and the parent "
            "attributes are left out of its output. Without this option the "
            "parent attributes in the output are placeholders."
        ),
    )
    case.add_argument(
        "--first-case-dir",
        type=str,
        default=None,
        help=(
            "Archived case root of the first case of the run, for a run made "
            "in several cases. The run's parent is read from this case. "
            "(default: for noresm, found by following RUN_REFCASE back from "
            "--case-dir while each case carries on the one before, which it "
            "does when it starts on the date it was started from and the two "
            "case names agree up to their first full stop; for cesm, "
            "--case-dir)"
        ),
    )
    case.add_argument(
        "--parent-case-dir",
        type=str,
        default=None,
        help=(
            "Archived case root of the parent run. (default: the directory "
            "named RUN_REFCASE beside the first case of the run)"
        ),
    )

    selection = parser.add_argument_group("which variables to produce")
    selection.add_argument(
        "--cmip-vars",
        nargs="*",
        help="CMIP variable names to process directly (bypasses variable search)",
    )
    selection.add_argument(
        "--run-all-from-yaml",
        action="store_true",
        help=(
            "Ignore the CMIP7 data request variable list and run every variable "
            "defined in the YAML mapping file"
        ),
    )
    selection.add_argument(
        "--custom-yaml",
        default=False,
        help="Custom YAML mapping file, overriding the packaged one (optional)",
    )

    paths = parser.add_argument_group("input and output")
    paths.add_argument(
        "--years",
        default=None,
        metavar="FIRST:LAST:INCREMENT",
        help=(
            "Years to CMORize, and how to split them across output files: "
            "1:50:10 writes five ten-year files. Spelled the same way as "
            "gen_timeseries.py --years-spec, so one value can be given to "
            "both. Which times fall in a window is read from the data's own "
            "time axis, not from any filename. Without this, all the times "
            "found are written to one file per variable, however many years "
            "that is."
        ),
    )

    paths.add_argument(
        "--outdir",
        type=str,
        default=".",
        help="Output directory for CMORized files (default: the current directory)",
    )
    paths.add_argument(
        "--tables-root",
        type=str,
        default=None,
        help="cmip7-cmor-tables checkout, overriding the model-specific default",
    )
    paths.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing outputs (default: False)",
    )

    behaviour = parser.add_argument_group("how to run")
    behaviour.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of Dask workers (default: 1, serial execution)",
    )
    behaviour.add_argument(
        "--test", action="store_true", help="Run in test mode with default paths"
    )
    behaviour.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging output",
    )
    behaviour.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Log output level (default: INFO)",
    )

    args = parser.parse_args()
    return args


def _priority_for_logging(data_request, cmip_var) -> str:
    """Return a stable priority label for logs, including synthetic variables."""
    if getattr(cmip_var, "is_synthetic", False):
        return "synthetic-from-yaml"
    return str(data_request.find_priority_per_variable(variable=cmip_var))


def parse_realization_initialization_physics_forcing(
    ripf_str: str,
) -> Tuple[str, str, str, str]:
    """Parse a string of the form rXiYpZfW into its components."""
    match = re.fullmatch(r"r(\d+)i(\d+)p(\d+)f(\d+)", ripf_str.strip())
    if not match:
        raise ValueError(
            f"Invalid realization-initialization-physics-forcing string {ripf_str!r}; expected rXiYpZfW (e.g. r1i1p1f1)"
        )
    realization_index, initialization_index, physics_index, forcing_index = (
        match.groups()
    )
    return (
        f"r{realization_index}",
        f"i{initialization_index}",
        f"p{physics_index}",
        f"f{forcing_index}",
    )


def get_experiment_info_from_tables(experiment_id: str, tables_root: Path) -> str:
    """
    Retrieve the experiment informations associated with a given experiment_id from the CMIP7 tables.
    """
    tables_path = Path(tables_root) / "tables-cvs/cmor-cvs.json"
    if not tables_path.exists():
        raise FileNotFoundError(f"Tables directory {tables_path} does not exist.")

    # Iterate through all JSON files in the tables directory
    try:
        with open(tables_path, "r") as f:
            data = json.load(f)
            cv = data.get("CV")
            if experiment_id in cv.get("experiment_id").keys():
                return data.get("CV").get("experiment_id").get(experiment_id)
    except Exception as e:
        logger.warning(f"Failed to read {tables_path}: {e}")

    raise ValueError(f"Experiment ID '{experiment_id}' not found in any CMIP7 table.")


def _format_duration(seconds: float) -> str:
    """Format a duration as h/m/s, dropping units that are zero."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m{secs:02d}s" if hours else f"{minutes}m{secs:02d}s"


def _rss_gb(peak: int) -> float:
    """Convert an ru_maxrss figure to GB."""
    # Linux reports kilobytes, macOS bytes
    return peak / 1024**2 if sys.platform != "darwin" else peak / 1024**3


def _peak_memory_gb() -> float:
    """Peak resident memory of this process so far, in GB.

    ru_maxrss is a high-water mark since the process started: it never falls, so
    it reports the largest the process has ever been, not what is held now.
    """
    return _rss_gb(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _peak_worker_memory_gb() -> float:
    """Peak resident memory of the largest finished worker, in GB.

    RUSAGE_SELF counts only the process that asks, so with --workers the
    variables are processed in children and this process reports almost
    nothing.  This reports the children instead.

    It is the largest single worker, not their total: the kernel keeps one
    high-water mark for all children together.  Multiply by the worker count
    for the worst case when sizing a node.
    """
    return _rss_gb(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)


def _prepare_native(mapping, ds_native, varname, cfg):
    """Realize a variable and keep it on the grid it arrives on.

    Formulas and unit conversion are applied; nothing is regridded.  Covers
    every native realm except sea ice, which needs its hemispheric variants.

    The x0/y0/x1/y1 loop is for CISM land ice, whose projected axes the writer
    needs to georeference the output.  Only CISM land ice has these variables,
    so the loop does nothing for the other realms.

    Returns (cmor_items, status).
    """
    realized = mapping.realize(ds_native, varname)
    ds_c = (
        realized
        if isinstance(realized, xr.Dataset)
        else xr.Dataset({varname: realized})
    )
    if "time_bounds" in ds_native and "time_bounds" not in ds_c:
        ds_c = ds_c.assign(time_bounds=ds_native["time_bounds"])
    for gname in ("x0", "y0", "x1", "y1"):
        if gname in ds_native and gname not in ds_c.coords and gname not in ds_c:
            ds_c = ds_c.assign({gname: ds_native[gname]})
    return [(ds_c, cfg)], "native grid (realize applied)"


def _prepare_seaice_native(mapping, ds_native, varname, frequency):
    """Realize sea ice on the native CICE (nj, ni) grid, one item per variant.

    Unlike the other native realms this uses realize_all, because the global
    means carry Northern and Southern Hemisphere variants that become separate
    published datasets.

    realize_all hands back one variable at a time, and a new dataset is built
    around it.  The lat/lon arrays come along, because xarray carries
    coordinates with a variable.  The bounds arrays are ordinary variables
    rather than coordinates, so they stay behind in the original dataset and
    have to be copied over here.  Only variants that are still maps need them;
    the hemispheric sums are single numbers.

    All of CICE's lat/lon and bounds arrays are copied, not just the T ones, so
    that for example siu and siv keep ULAT/ULON.

    Returns (cmor_items, status).
    """
    cmor_items = []
    for da, variant_cfg in mapping.realize_all(ds_native, varname, freq=frequency):
        ds_v = da if isinstance(da, xr.Dataset) else xr.Dataset({varname: da})
        if "time_bounds" in ds_native and "time_bounds" not in ds_v:
            ds_v = ds_v.assign(time_bounds=ds_native["time_bounds"])
        if "nj" in da.dims and "ni" in da.dims:
            for gname in CICE_GRID_VARS:
                if gname in ds_native and gname not in ds_v:
                    ds_v = ds_v.assign({gname: ds_native[gname]})
            field = ds_v[varname]
            if not (
                field.attrs.get("coordinates") or field.encoding.get("coordinates")
            ):
                # The input is named by the mapping, not by the branded output.
                sources = variant_cfg.get("raw_variables") or []
                source = variant_cfg.get("source") or (
                    sources[0] if len(sources) == 1 else varname
                )
                native = ds_native.get(source)
                if native is not None:
                    coords_attr = native.attrs.get(
                        "coordinates"
                    ) or native.encoding.get("coordinates")
                    if coords_attr:
                        field.attrs["coordinates"] = coords_attr
        cmor_items.append((ds_v, variant_cfg))
    return (
        cmor_items,
        f"seaIce field ({len(cmor_items)} variant(s), realize_all applied)",
    )


def _prepare_regridded(
    mapping, ds_native, varname, cfg, resolution, model, tables_root, ocn_fx_fields
):
    """Realize a variable and regrid it to the target lat/lon grid.

    plev39 is a special case: it is regridded, then averaged over longitude
    and interpolated onto the plev39 pressure levels.

    Returns the cmor_items list.  Unlike the native helpers this reports no
    status: the regridded path records its result after writing, not here.
    """
    if cfg.get("levels", {}).get("name") == "plev39":
        logger.info(
            "Processing plev39 variable %s: realize → regrid to lat/lon "
            "→ zonal_mean_on_pressure_grid",
            varname,
        )
        # Realize the variable — handles single-source and formula cases uniformly.
        realized = mapping.realize(ds_native, varname)

        # normalizes the result to always be a DataArray:
        #   - If realize returned a DataArray directly → use it as-is
        #   - If realize returned a Dataset → extract the named variable from it: realized[varname]
        # After this line, da_realized is always an xr.DataArray containing the CMIP variable
        # on the native SE/ncol grid — whether it came from a direct mapping or a formula evaluation.
        da_realized = (
            realized if isinstance(realized, xr.DataArray) else realized[varname]
        )

        # Build a dataset with the realized variable plus PS for pressure
        # computation.  The 1-D coefficients (hyam, hybm, P0, lev) are carried
        # through unchanged by regrid_to_latlon_ds via _attach_vertical_metadata.
        ds_to_regrid = xr.Dataset({varname: da_realized})
        for aux in ("PS", "hyam", "hybm", "P0", "lev"):
            if aux in ds_native:
                ds_to_regrid[aux] = ds_native[aux]

        # Regrid variable and PS from the native (SE/ncol) grid to lat/lon.
        vars_to_regrid = [varname] + [v for v in ("PS",) if v in ds_to_regrid]
        ds_latlon = regrid_to_latlon_ds(
            ds_to_regrid,
            vars_to_regrid,
            resolution,
            model,
            time_from=ds_native,
            dtype="float32",
        )

        # Zonal mean over lon then interpolate to plev39 pressure levels.
        da = zonal_mean_on_pressure_grid(
            ds_latlon,
            varname,
            tables_path=tables_root / "tables",
            target="plev39",
        )
        ds_cmor = xr.Dataset({varname: da})
        if "time_bounds" in ds_native and "time_bounds" not in ds_cmor:
            ds_cmor = ds_cmor.assign(time_bounds=ds_native["time_bounds"])
        cmor_items = [(ds_cmor, cfg)]
    else:
        # lnd/atm and anything else: regrid to the target grid
        logger.debug("Processing %s (atm/lnd or other)", varname)
        # Obtain an xr.Dataset (ds_cmor) with the requested CMIP variable ready for CMOR.
        # (this will include mapping from SE to lat/lon)
        ds_cmor = realize_regrid_prepare(
            resolution,
            model,
            mapping,
            ds_native,
            varname,
            tables_path=tables_root / "tables",
            regrid_kwargs={
                "dtype": "float32",
                # Stated per variable in the mapping YAML rather than looked up
                # in a shared name list, so an ocean field can ask for bilinear.
                "method": cfg.get("regrid_method", "conservative"),
            },
            open_kwargs={"decode_timedelta": True},
        )
        logger.debug("ds_cmor is not None")

        # Attach ocn_fx_fields to regridded output for writing
        if ocn_fx_fields is not None:
            ds_cmor = ds_cmor.merge(ocn_fx_fields)
        cmor_items = [(ds_cmor, cfg)]

    return cmor_items


def _job_name(kwargs) -> str:
    """Name one submitted job: the variable, and its window when there is one."""
    window = kwargs.get("window")
    name = _job_variable_name(kwargs["cmip_var"])
    return f"{name} years {window[0]}-{window[1]}" if window else name


def _job_variable_name(cmip_var: VariableRef) -> str:
    """Return the branded name a job is reported under."""
    return cmip_var.branded_variable_name.name


def _attempted_variable_count(variables: Sequence[VariableRef]) -> int:
    """Count unique variables represented by the submitted processing jobs."""
    return len({_job_variable_name(variable) for variable in variables})


def process_one_var(
    cmip_var,
    mapping,
    inputfiles,
    tables_root,
    outdir,
    resolution,
    case_resolution,
    model,
    realm="atmos",
    frequency="mon",
    ripf_index="r1i1p1f1",
    ocn_fx_fields=None,
    ice_sheet=None,
    experiment=None,
    data_version=None,
    window=None,
    branch=None,
) -> list[tuple[str, str]]:
    """Compute+write one CMIP variable. Returns a list of (varname, 'ok' or error message) tuples.

    ``resolution`` is the grid this realm regrids from; ``case_resolution`` is
    the resolution the case was run at, which identifies it for the metadata.
    They are the same string only for the atmosphere and land realms.
    """
    varname = cmip_var.branded_variable_name.name

    # At this point you have a cmip_var (metadata from database query for the target variable)
    # queried a cmor database from the cloud
    logger.debug(f"Starting processing for variable: {varname}")
    var_start = time.monotonic()
    results = [(str(varname), "started")]

    try:
        # This is what maps the CESM/NorESM history variable(s) to the cmor variable
        # This is obtained from reading the input yaml file
        cfg = mapping.get_cfg(varname)
    except KeyError:
        logger.warning(f"Skipping '{varname}': no entry found in mapping YAML")
        results.append((varname, "WARNING: no mapping in YAML"))
        return results
    except Exception as e:
        logger.error(f"Error retrieving config for {varname}: {e}")
        results.append((varname, f"ERROR: {e}"))
        return results

    # CMIP grid labels to write for this variable.  Most variables are written
    # once, on the regridded grid; a few MOM6 fields are requested on both the
    # native tripolar grid and the regridded one, hence the loop.  There is no
    # default: every variable states its grids, so a missing key is a mapping
    # error rather than something to guess at.
    grids = cfg.get("grids")
    if not grids:
        logger.error("no grids specified for %s in the mapping YAML", varname)
        results.append((str(varname), "ERROR: no grids in mapping YAML"))
        return results

    for grid in grids:
        logger.info(f"Processing {varname} on grid {grid}")

        # ---------------------------------------------
        # Read in time series, do the mapping and then regrid if necessary
        # ---------------------------------------------
        # cmor_items is a list of (ds_cmor, write_cfg) — one per variant
        cmor_items = []
        try:
            open_kwargs = None
            if realm in ("ocean", "seaIce", "landIce"):
                open_kwargs = {"decode_timedelta": False}
            logger.debug("Opening native data for variable %s", varname)

            # ds_native is an xarray dataset for the CESM/NorESM time series files
            # open_native_for_cmip_vars is in pipeline.py.  An fx variable is
            # read from a raw history file instead; see open_native_static.
            opener = (
                open_native_static if frequency == "fx" else open_native_for_cmip_vars
            )
            extra = {} if frequency == "fx" else {"parallel": False}
            ds_native, var = opener(
                varname,
                inputfiles,
                mapping,
                use_cftime=True,
                open_kwargs=open_kwargs,
                **extra,
            )
            if ds_native is None:
                logger.debug(f"Source variable(s) not found for {varname}, skipping")
                results.append((varname, "WARNING: Source variable(s) not found."))
                continue

            # One window of years, taken before anything else happens: the
            # regridding and the vertical interpolation then only ever see a
            # window's worth, and the output file covers that window.
            if window is not None:
                first, last = window
                # CISM writes no time bounds and stamps a year's record at the
                # end of that year, so a land-ice time belongs to the year
                # that ends at it.  The record at the start of the run then
                # falls before the first window: no time step has been taken
                # in it, and its fluxes are zero.
                stamped_at_end = is_stamped_at_end(realm, ds_native)
                windowed = select_years(
                    ds_native, first, last, stamped_at_end=stamped_at_end
                )
                if windowed is None:
                    logger.warning(
                        "%s has no data in years %d-%d; no file written",
                        varname,
                        first,
                        last,
                    )
                    results.append(
                        (varname, f"WARNING: nothing in years {first}-{last}")
                    )
                    continue
                logger.info(
                    "%s: years %d-%d, %d time(s) of %d",
                    varname,
                    first,
                    last,
                    windowed.sizes.get("time", 0),
                    ds_native.sizes.get("time", 0),
                )
                ds_native = windowed
            if model == "cesm":
                # Append ocn_fx_fields to ds_native if available
                # fx - grid definition like topography, fraction
                if realm == "ocean" and ocn_fx_fields is not None:
                    logger.debug("adding ocn_fx_fields to ds_native")
                    ds_native = ds_native.merge(ocn_fx_fields)

            # Output ds_native keys
            logger.debug(
                "ds_native keys: %s for var %s",
                list(ds_native.variables.keys()),
                varname,
            )
            # A missing source variable is logged and skipped rather than
            # raised: one unmappable variable should not cost the whole run.
            # The result list records it so the summary reports what was lost.
            if var is None:
                logger.error(f"Source variable(s) not found for {varname}")
                results.append((varname, "WARNING: Source variable(s) not found."))
                continue

            # 'gn' means write the data on the grid it arrives on, which
            # covers a global sum whose formula has already collapsed that
            # grid.  The realm still decides what has to ride along -- sea ice
            # needs its NH/SH variants and the CICE grid definition, land ice
            # its projected axes -- so the realm dispatch sits inside this arm.
            if grid == "gn":
                if realm == "seaIce":
                    cmor_items, status = _prepare_seaice_native(
                        mapping, ds_native, varname, frequency
                    )
                else:
                    # ocean, land ice and anything else on its native grid
                    cmor_items, status = _prepare_native(
                        mapping, ds_native, varname, cfg
                    )
                results.append((str(varname), status))
            elif grid == "gr":
                cmor_items = _prepare_regridded(
                    mapping,
                    ds_native,
                    varname,
                    cfg,
                    resolution,
                    model,
                    tables_root,
                    ocn_fx_fields,
                )
            else:
                logger.error(
                    "unrecognised grid label %r for %s; expected gn or gr",
                    grid,
                    varname,
                )
                results.append((str(varname), f"ERROR: bad grid label {grid!r}"))
                continue
        except (FileNotFoundError, KeyError) as e:
            results.append((varname, f"ERROR {model} file not not found: {e}"))
            continue
        except Exception as e:
            logger.error(
                "Exception during regridding of %s: %r",
                varname,
                e,
            )
            raise

        # ---------------------------------------------
        # CMORize — loop over variants (usually just one)
        # ---------------------------------------------
        shortname = str(getattr(cmip_var, "physical_parameter").name)
        cmip7name = cmip_var.attributes["branded_variable_name"]
        for ds_cmor_write, write_cfg in cmor_items:
            try:
                # Under the realm, as the timeseries are: a run writes one
                # CMOR logfile per variable, so a shared directory mixes every
                # realm's together and makes a failure hard to find.
                log_dir = outdir / "logs" / realm

                # Global/dataset attributes assembled from the CV plus the
                # per-model dataset config; replaces the packaged cmor_dataset
                # JSON files.  frequency, variant indices, experiment metadata
                # and the grid_label are already baked in, so only the
                # per-variable region is set below.
                # case_resolution, not resolution: source_id,
                # nominal_resolution and grid_label are keyed by the resolution
                # the case was run at (ne16 is NorESM3-LM at 250 km, ne30 is
                # NorESM3-MM at 100 km), while resolution is the grid this realm
                # regrids from.  Passing the latter (tnx1v4 for sea ice) matches
                # nothing, and the dataset is labelled with the fallbacks.
                native_velocity_point = False
                if grid == "gn" and realm == "seaIce":
                    field = ds_cmor_write[varname]
                    if "nj" in field.dims and "ni" in field.dims:
                        lat, lon = cice_horizontal_coords(ds_cmor_write, field)
                        native_velocity_point = (
                            lat is not None
                            and lon is not None
                            and str(lat.name).upper() == "ULAT"
                            and str(lon.name).upper() == "ULON"
                        )
                elif grid == "gn" and realm == "landIce" and ice_sheet == "gris":
                    native_velocity_point = cism_horizontal_dims(
                        ds_cmor_write[varname].dims
                    ) == ("x0", "y0")
                dataset_cfg = build_dataset_cfg(
                    model=model,
                    resolution=case_resolution,
                    experiment=experiment,
                    frequency=frequency,
                    ripf=ripf_index,
                    tables_root=tables_root,
                    data_version=data_version,
                    realm=realm,
                    branch=branch,
                    native_velocity_point=native_velocity_point,
                )
                # A rerun overwrites the log it replaces.
                region = write_cfg.get("region", "glb")
                span = f"_{window[0]}-{window[1]}" if window else ""
                with CmorSession(
                    tables_root=tables_root,
                    log_dir=log_dir,
                    log_name=f"cmor_{varname}_{region}_{frequency}{span}.log",
                    dataset_attrs=dataset_cfg,
                    outdir=outdir,
                    ice_sheet=ice_sheet,
                    realm=realm,
                ) as cm:
                    set_cur_dataset_attribute("region", region)

                    logger.info(
                        f"Writing CMOR variable {cmip7name} with frequency {frequency}"
                    )
                    vdef = type(
                        "VDef",
                        (),
                        {
                            "name": shortname,
                            "table": write_cfg.get("table", "atmos"),
                            "units": write_cfg.get("units", ""),
                            "positive": write_cfg.get("positive"),
                            "cell_methods": write_cfg.get("cell_methods", None),
                            "long_name": write_cfg.get("long_name", None),
                            "standard_name": write_cfg.get("standard_name", None),
                            "levels": write_cfg.get("levels", None),
                            "branded_variable_name": cmip7name,
                            "grid_label": dataset_cfg.get("grid_label"),
                        },
                    )()
                    # Now use CMOR utility to write out netcdf variable
                    written_path = cm.write_variable(ds_cmor_write, cmip_var, vdef)

                # Done after the write, so a file is only ever removed once
                # its replacement is on disk.
                remove_superseded(written_path)

                # A high-water mark for the process, so this is the largest any
                # variable has needed so far, not this one alone. A jump from the
                # previous line means this variable exceeded all before it.
                logger.info(
                    "Finished processing for %s on grid %s "
                    "(%s, peak so far %.1f GB)",
                    varname,
                    grid,
                    _format_duration(time.monotonic() - var_start),
                    _peak_memory_gb(),
                )
                results.append((str(cmip7name), "ok"))
            except Exception as e:
                logger.error(
                    f"Exception while processing {varname} on grid {grid}: {e!r}"
                )
                results.append((str(varname), f"ERROR: {e!r}"))
    logger.debug(f"Completed all processing for variable: {varname}, results {results}")
    return results


def _cmor_exit_code(
    owned_variables: Sequence[object],
    written_variables: list[str],
    ownership: MappingOwnership,
) -> int:
    """Choose the driver exit code from eligible and written variables."""
    if written_variables:
        return 0
    if not owned_variables:
        if ownership.mapped_elsewhere and not ownership.unmapped:
            return 0
        return NOTHING_TO_WRITE
    return 1


def main():
    run_start = time.monotonic()
    args = parse_args()

    # Set the level package-wide: setting only the driver's logger left
    # cmor_writer, pipeline and regrid at the root level.
    logging.getLogger("cmip7_prep").setLevel(getattr(logging, args.log_level))
    logger.setLevel(getattr(logging, args.log_level))
    logger.debug(f"Parsed arguments: {args}")

    # Checked here as well as where it is used, so a mistyped version fails
    # before any variable is read rather than in a worker.
    try:
        checked_data_version(args.data_version)
    except ValueError as exc:
        logger.error("%s", exc)
        sys.exit(2)

    # Set variables used below
    OUTDIR = args.outdir
    # The grid to regrid from follows from the model and realm; see grids.py.
    try:
        resolution = resolution_for(args.model, args.realm, args.model_res)
    except ValueError as exc:
        logger.error("%s", exc)
        sys.exit(2)
    logger.info(
        "input grid for realm %s is %s (atmosphere/land ran at %s)",
        args.realm,
        resolution,
        args.model_res,
    )
    model = args.model
    frequency = args.frequency
    realm = args.realm
    logger.debug("Realm is %s", realm)
    ripf_index = args.variant_label

    # Ocean only: ocean fx fields (deptho, areacello, sftof) are read
    # from the MOM6 static file and merged into the native data and
    # the CMOR output.
    ocn_fx_fields = None
    if model == "cesm" and realm == "ocean":
        if args.ocn_static_file:
            ocn_fx_fields = ocean_fx_fields(args.ocn_static_file)
            logger.info(
                "Loaded ocean fx fields from %s: %s",
                args.ocn_static_file,
                list(ocn_fx_fields),
            )
    elif args.ocn_static_file:
        logger.warning(
            "Ignoring --ocn-static-file: it supplies ocean fx fields, which "
            "model=%s realm=%s does not use",
            model,
            realm,
        )

    # Determine time series directory (TSDIR)
    TSDIR = Path(args.tsdir)
    if not TSDIR.is_dir():
        logger.error("Time series directory %s does not exist", TSDIR)
        sys.exit(1)

    # The branch attributes are the same for every variable of this realm.
    branch = None
    if args.case_dir:
        try:
            branch = branch_attributes(
                args.case_dir,
                realm,
                TSDIR,
                args.parent_case_dir,
                first_case_dir=args.first_case_dir,
                follow_continuations=args.model == "noresm",
            )
        except (FileNotFoundError, ValueError) as exc:
            logger.error("Cannot work out the branch attributes: %s", exc)
            sys.exit(2)
        logger.info("Branch attributes: %s", branch or "the run has no parent")
    else:
        logger.warning(
            "No --case-dir was given, so the parent attributes in the output "
            "are placeholders."
        )

    # Make output directory if it does not exist
    OUTDIR = Path(args.outdir)
    OUTDIR.mkdir(parents=True, exist_ok=True)

    # Load and evaluate the CMIP mapping YAML file for this model and realm
    if custom_yaml := args.custom_yaml:
        logger.info(f"Using custom YAML mapping file: {custom_yaml}")
        mapping = Mapping.from_yaml(custom_yaml)
    else:
        if model not in REALM_YAML_MAP:
            logger.error(
                f"Unknown model '{model}': must be one of {list(REALM_YAML_MAP)}"
            )
            sys.exit(1)
        yaml_filename = REALM_YAML_MAP[model].get(realm)
        if yaml_filename is None:
            logger.error(f"No YAML mapping defined for model={model}, realm={realm}")
            sys.exit(1)
        logger.info(f"Loading mapping YAML: {yaml_filename}")
        mapping = Mapping.from_packaged_default(filename=yaml_filename)
    mapping.default_freq = frequency

    logger.info("Loading data request content %s", realm)
    content_dic = dt.get_transformed_content()
    logger.info("Content dictionary obtained")
    DR = dr.DataRequest.from_separated_inputs(**content_dic)
    cmip_vars = []

    if not args.run_all_from_yaml:
        cmip_vars = DR.find_variables(
            skip_if_missing=False,
            operation="all",
            cmip7_frequency=frequency,
            modelling_realm=realm,
            experiment=args.experiment,
        )
        # The data request sometimes returns an extra '30S-90S' regional copy of a
        # variable in addition to the global one. We don't produce that regional
        # output, so drop those entries -- but only when a non-regional copy of
        # the same variable is actually present to fall back to. Some
        # experiments (e.g. piControl for cltmodis) return the '30S-90S' entry
        # as the variable's *only* entry; dropping it unconditionally there
        # would silently lose the variable instead of de-duplicating it.
        names_with_other_region = {
            v.branded_variable_name.name
            for v in cmip_vars
            if getattr(getattr(v, "region", None), "value", None) != "30S-90S"
        }
        filtered_vars = []
        for v in cmip_vars:
            region = getattr(v, "region", None)  # region object, or None if missing
            region_value = getattr(
                region, "value", None
            )  # the text, e.g. 'glb' or '30S-90S'
            if (
                region_value == "30S-90S"
                and v.branded_variable_name.name in names_with_other_region
            ):
                logger.debug("Skipping regional duplicate: %s", v)
                continue  # skip this entry, don't keep it
            filtered_vars.append(v)
        cmip_vars = filtered_vars

    if args.run_all_from_yaml:
        logger.info(
            "Running with --run-all-from-yaml: assembling variables from the YAML mapping"
        )
        cmip_vars_rich = DR.find_variables(
            skip_if_missing=False,
            operation="all",
            cmip7_frequency=frequency,
            modelling_realm=realm,
        )
        cmip_vars, synthesized_names = assemble_yaml_defined_cmip_vars(
            mapping,
            cmip_vars_rich,
            data_request=DR,
            freq=frequency,
            realm=realm,
        )
        logger.info(
            "Resolved %s YAML variables: %s reused from data request, %s synthesized",
            len(cmip_vars),
            len(cmip_vars) - len(synthesized_names),
            len(synthesized_names),
        )
        for varname in synthesized_names:
            logger.info("Synthesized variable %s from YAML mapping", varname)

    # Determine cmip variables that will process
    if args.cmip_vars:
        # Make a copy of the cmip_vars from the data request
        tmp_cmip_vars = cmip_vars
        # Now process the cmip_vars from the input argument, if any
        cmip_vars = []
        for var in tmp_cmip_vars:
            logger.debug(
                "Checking variable %s in %s relative to the data request",
                var.branded_variable_name.name,
                args.cmip_vars,
            )
            if var.branded_variable_name.name in args.cmip_vars:
                logger.info(
                    "Adding variable %s with priority %s",
                    var.branded_variable_name.name,
                    _priority_for_logging(DR, var),
                )
                if var.branded_variable_name.name not in [
                    v.branded_variable_name.name for v in cmip_vars
                ]:
                    cmip_vars.append(var)

    mappings = load_mapping_catalog(
        model,
        REALM_YAML_MAP,
        selected_realm=realm,
        selected_mapping=mapping,
    )
    owners = mapping_owners(mappings, frequency)
    requested_names = {var.branded_variable_name.name for var in cmip_vars}
    ownership = classify_mapping_ownership(requested_names, owners, realm)
    results: list[tuple[str, str]] = []
    attempted_jobs: list[VariableRef] = []

    # Report requested variables mapped to one or more different realms.
    for varname, owner_realms in sorted(ownership.mapped_elsewhere.items()):
        logger.info(
            "Skipping %s: mapping owners are realm(s) %s, not %s",
            varname,
            ", ".join(owner_realms),
            realm,
        )
        results.append((varname, f"INFO: mapped in realm(s) {', '.join(owner_realms)}"))
    # Report requested variables that do not appear in any realm mapping.
    for varname in sorted(ownership.unmapped):
        logger.warning(
            "No mapping for requested variable %s in any %s realm YAML",
            varname,
            model,
        )
        results.append((varname, "ERROR: no mapping in any realm YAML"))
    cmip_vars = [
        var
        for var in cmip_vars
        if var.branded_variable_name.name in ownership.owned_here
    ]
    logger.info(f"CMORIZING {len(cmip_vars)} variables")

    # One entry per variable, each saying "ok" or why it was not written.
    # Checked at the end of main to decide whether the run succeeded.
    # Load requested variables
    if len(cmip_vars) > 0:
        # Glob the union of every time sampling for this realm and frequency.
        # Each variable is narrowed to its own sampling inside the loop below,
        # using the signifier in its branded name -- CMIP7 frequency alone
        # cannot tell a time-averaged variable from an instantaneous one.
        include_patterns = (
            []
            if frequency == "fx"
            else get_include_patterns(
                model, realm, frequency, ice_sheet=args.ice_sheet, sampling=None
            )
        )

        # Determine TABLES directory
        _default_tables = Path(__file__).parent.parent / "cmip7-cmor-tables"
        if args.tables_root:
            tables_root = Path(args.tables_root)
            if not Path(tables_root).exists:
                logger.error(f"input tables-root path {tables_root} does not exist")
                sys.exit(1)
        elif model == "noresm" and Path(TABLES_noresm).exists():
            tables_root = Path(TABLES_noresm)
        else:
            tables_root = _default_tables
            if not Path(tables_root).exists:
                logger.error(f"default_tables path {tables_root} does not exist")
                sys.exit(1)
        logger.info(f"Using CMOR tables from: {tables_root}")
        # Lets the mapping fill each variable's table, units and levels.
        mapping.tables_root = tables_root
        mapping.realm = realm

        # Determine time series files.  An fx run reads one raw history file
        # instead: see first_history_file_for_fx for why.
        fx_mode = frequency == "fx"
        if fx_mode:
            first = first_history_file_for_fx(
                model, realm, TSDIR, ice_sheet=args.ice_sheet
            )
            all_ts_files = [first] if first is not None else []
            include_patterns = ["(first time-averaged history file)"]
            if first is not None:
                logger.info("Reading time-invariant fields from %s", first)
        else:
            all_ts_files = sorted(
                {
                    path
                    for pattern in include_patterns
                    for path in Path(TSDIR).glob(f"*{pattern}*.nc")
                }
            )
        logger.info(
            f"Found {len(all_ts_files)} candidate timeseries files "
            f"matching {include_patterns}"
        )
        if not all_ts_files:
            logger.error(
                f"No timeseries files found in {TSDIR} matching {include_patterns}"
            )
            sys.exit(1)

        # One window per output file.  None means no splitting: every time
        # found goes into one file per variable, as before --years existed.
        # A time-invariant field has no years to split.
        if args.years and fx_mode:
            logger.info("Ignoring --years: fx variables have no time axis")
        if needs_years(realm) and not args.years and not fx_mode:
            logger.error("--years is required for %s. %s", realm, YEARS_NEEDED)
            sys.exit(2)
        if args.years and not fx_mode:
            try:
                windows = year_windows(args.years)
            except ValueError as exc:
                logger.error("%s", exc)
                sys.exit(2)
            logger.info(
                "Writing %d window(s) of years: %s",
                len(windows),
                ", ".join(f"{a}-{b}" for a, b in windows),
            )
        else:
            windows = [None]

        # Deferred per-variable work, computed together once the loop ends.
        pending = []
        for v in cmip_vars:
            varname = v.branded_variable_name.name
            # Filter to only files containing the native model vars needed for this variable
            try:
                model_vars = _collect_required_model_vars(mapping, [varname])
            except Exception:
                model_vars = []
            # Without a mapping there are no source variables to match against,
            # so the file search below would always come up empty and report a
            # missing-data problem instead of the missing mapping already
            # logged by _collect_required_model_vars.
            if not model_vars:
                results.append((varname, "ERROR: no mapping in YAML"))
                continue
            if fx_mode:
                # Written once per dataset: a later run, another period or a
                # repeat of this one finds it in place and leaves it.
                present = existing_fx_files(
                    OUTDIR, varname, args.experiment, ripf_index
                )
                if present and not args.overwrite:
                    logger.info(
                        "%s already written (%s); skipping. Pass --overwrite "
                        "to write it again.",
                        varname,
                        present[0],
                    )
                    results.append((varname, ALREADY_PRESENT))
                    continue
                ts_files = list(all_ts_files)
            else:
                # Narrow to the history files this variable's sampling lives
                # in.  Without this an instantaneous variable would be built
                # from time-averaged input: well-formed output, silently
                # wrong values.
                try:
                    var_patterns = patterns_for_variable(
                        model, realm, frequency, varname, ice_sheet=args.ice_sheet
                    )
                except ValueError as exc:
                    logger.warning("Skipping %s: %s", varname, exc)
                    results.append((varname, NO_INPUT))
                    continue
                ts_files = sorted(
                    {
                        p
                        for p in all_ts_files
                        if any(pattern in p.name for pattern in var_patterns)
                        and any(_filename_contains_var(p, mv) for mv in model_vars)
                    }
                )
            if not ts_files:
                logger.error(f"No timeseries files found for variable {varname}")
                continue
            else:
                logger.debug(
                    f"Found {len(ts_files)} timeseries files for variable {varname} "
                    f"(model vars: {model_vars})"
                )
            # The data-request object cannot be pickled, so it cannot reach a
            # worker; VariableRef carries the strings that are actually read.
            # Used on both paths so the two behave identically.
            var_ref = VariableRef.from_data_request(v)
            # A variable and a window together are one unit of work: each
            # writes its own file, and each holds only that window's data, so
            # five windows is five smaller jobs rather than one large one.
            for window in windows:
                attempted_jobs.append(var_ref)
                if args.workers == 1:
                    try:
                        res = process_one_var(
                            var_ref,
                            mapping,
                            ts_files,
                            tables_root,
                            OUTDIR,
                            resolution,
                            args.model_res,
                            model,
                            realm=realm,
                            frequency=frequency,
                            ocn_fx_fields=ocn_fx_fields,
                            ripf_index=ripf_index,
                            ice_sheet=args.ice_sheet,
                            experiment=args.experiment,
                            data_version=args.data_version,
                            window=window,
                            branch=branch,
                        )
                        results.extend(res)
                    except Exception as exc:
                        logger.error(
                            "FAILED %s%s: %s",
                            var_ref,
                            f" years {window[0]}-{window[1]}" if window else "",
                            exc,
                            exc_info=True,
                        )
                        continue
                else:
                    # Collected, not run: submitting one variable here and
                    # waiting for it would process them one at a time however
                    # many workers there are, which is what --workers used to
                    # do.  They are all submitted together after the loop.
                    pending.append(
                        {
                            "cmip_var": var_ref,
                            "mapping": mapping,
                            "inputfiles": ts_files,
                            "tables_root": tables_root,
                            "outdir": OUTDIR,
                            "resolution": resolution,
                            "case_resolution": args.model_res,
                            "model": model,
                            "realm": realm,
                            "frequency": frequency,
                            "ripf_index": ripf_index,
                            "ocn_fx_fields": ocn_fx_fields,
                            "ice_sheet": args.ice_sheet,
                            "experiment": args.experiment,
                            "data_version": args.data_version,
                            "window": window,
                            "branch": branch,
                        }
                    )

        if pending:
            # Each variable in its own freshly started process.
            #
            # Fresh, because importing xesmf starts ESMF and a forked copy
            # inherits a Python object that says ESMF is running while the
            # state it refers to did not survive the fork.
            #
            # Its own process, because CMOR keeps one session per process and
            # two variables sharing one would corrupt each other's tables.
            #
            # A plain pool rather than dask: dask runs each task on a worker
            # thread, and ESMF ties its virtual machine to the thread that
            # started it, so every regrid failed with "ESMCI::VM::getCurrent()
            # Could not determine current VM".  A pool runs the work in the
            # child's main thread.  scripts/esmf_worker_check.py is the check
            # that this mechanism works, and gen_timeseries.py spreads its
            # file reads the same way.
            logger.info(
                "Processing %d job(s) across %d worker process(es)",
                len(pending),
                args.workers,
            )
            context = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(
                max_workers=min(args.workers, len(pending)),
                mp_context=context,
                # So that killing this run does not leave workers behind
                # holding their memory.
                initializer=die_with_parent,
            ) as pool:
                # Labelled with the window as well as the variable: the same
                # variable is submitted once per window, so the name alone
                # would not say which job failed.
                futures = {
                    pool.submit(process_one_var, **kwargs): _job_name(kwargs)
                    for kwargs in pending
                }
                for future in as_completed(futures):
                    name = futures[future]
                    try:
                        result = future.result()
                    except Exception as exc:  # pylint: disable=broad-except
                        logger.error("FAILED %s: %s", name, exc, exc_info=True)
                        results.append((str(name), f"ERROR: {exc!r}"))
                        continue
                    if isinstance(result, list):
                        results.extend(result)
                    elif isinstance(result, tuple) and len(result) == 2:
                        results.append(result)
                    else:
                        results.append((str(result), "unknown"))

        for v, status in set(results):
            logger.debug(f"Variable {v} processed with status: {status}")
    else:
        logger.info("No results to process.")
    worker_peak = _peak_worker_memory_gb()
    if worker_peak > 0:
        logger.info(
            "Run complete in %s, peak memory %.1f GB here and %.1f GB in the "
            "largest worker",
            _format_duration(time.monotonic() - run_start),
            _peak_memory_gb(),
            worker_peak,
        )
    else:
        logger.info(
            "Run complete in %s, peak memory %.1f GB",
            _format_duration(time.monotonic() - run_start),
            _peak_memory_gb(),
        )

    # If there is nothing to write a warning should be issued.
    no_input = sorted({name for name, status in results if status == NO_INPUT})
    if no_input:
        logger.warning(
            "%d variable(s) had no input files and were not written: %s",
            len(no_input),
            ", ".join(no_input),
        )
    present = sorted({name for name, status in results if status == ALREADY_PRESENT})
    results = [(name, status) for name, status in results if status != NO_INPUT]
    # Mapped-elsewhere-only requests are a successful no-op; no eligible
    # variables return the runner's no-work code, while failed writes are fatal.
    written = [name for name, status in results if status == "ok"]
    exit_code = _cmor_exit_code(cmip_vars, written, ownership)
    if exit_code == NOTHING_TO_WRITE:
        logger.warning(
            "Nothing to write for realm %s at %s frequency: no requested "
            "variables are mapped to this realm.",
            args.realm,
            frequency,
        )
        sys.exit(exit_code)

    # Every variable needed was already on disk from an earlier run.
    if present and len(present) == len({name for name, _ in results}):
        logger.info(
            "All %d variable(s) were already written; nothing to do", len(present)
        )
        return

    if exit_code == 0:
        if not written:
            logger.info(
                "No variables are owned by realm %s; requested variables are "
                "mapped to other realms.",
                realm,
            )
        else:
            logger.info("Wrote %d variable(s)", len(written))
        return

    # Every eligible variable was skipped or failed before producing output.
    logger.error(
        "No variables were written. Attempted %d of %d realm-owned "
        "variables; see the warnings and errors above for details.",
        _attempted_variable_count(attempted_jobs),
        len(cmip_vars),
    )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
