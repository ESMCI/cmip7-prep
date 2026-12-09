# cmip7_prep/pipeline.py
"""Open native MODEL timeseries, realize mappings, optional vertical transforms, and regrid."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Union, Dict, List
import re
import logging
import xarray as xr

from .mapping_compat import Mapping
from .regrid import regrid_to_latlon_ds
from .vertical import to_plev

logger = logging.getLogger(__name__)
# --------------------------- file discovery ---------------------------

_VAR_TOKEN = re.compile(r"(?<![A-Za-z0-9_])([A-Za-z0-9_]+)(?![A-Za-z0-9_])")


def _filename_contains_var(
    path: Union[str, Path], var: str, fname_pattern: Optional[str] = None
) -> bool:
    """
    True if filename contains the variable as a dot-delimited token: '.var.'
    or matches the optional fname_pattern substring.

    Example matches: '...cam.h0.TS.0001-01.nc' contains '.TS.' -> True
    >>> _filename_contains_var("b.e30.fredscomp.cam.h1.TS.ne30pg3.001.nc", "TS")
    True
    >>> _filename_contains_var("b.e30.fredscomp.cam.h1.PS.ne30pg3.001.nc", "TS")
    False
    >>> _filename_contains_var(Path("b.e30.fredscomp.cam.h1.TS.ne30pg3.001.nc"), "TS")
    True
    >>> _filename_contains_var("file.TS.001.nc", "TS", fname_pattern=".001.")
    True
    """
    name = Path(path).name
    needle = f".{var}."
    if fname_pattern is not None:
        return fname_pattern in name and needle in name
    logger.debug("Checking if filename '%s' contains variable token '%s'", name, needle)
    return needle in name


def _collect_required_model_vars(
    mapping: Mapping, cmip_vars: Sequence[str]
) -> List[str]:
    """Gather all native model vars needed to realize the requested CMIP vars."""
    needed: set[str] = set()
    for var in cmip_vars:
        try:
            cfg = mapping.get_cfg(var) or {}
        except KeyError:
            logger.warning("=" * 60)
            logger.warning("No mapping found in %s for variable %s", mapping.path, var)
            continue
        src = cfg.get("source")
        raws = cfg.get("raw_variables") or cfg.get("sources") or []
        if src:
            needed.add(src)
        for raw in raws:
            # 'sources' items may be dicts with 'model_var'
            if isinstance(raw, dict) and "model_var" in raw:
                needed.add(raw["model_var"])
            elif isinstance(raw, str):
                needed.add(raw)
        # vertical dependencies if plev19 or plev39
        levels = cfg.get("levels") or {}
        if "plev" in (levels.get("name") or "").lower():
            needed.update({"PS", "hyam", "hybm", "P0"})
        elif (levels.get("name") or "").lower() in {
            "standard_hybrid_sigma",
            "standard_hybrid_sigma_half",
        }:
            # Half levels need the same inputs: the interface coefficients are
            # the axis values there rather than the bounds of the midpoints.
            needed.update({"PS", "hyam", "hybm", "hyai", "hybi", "P0", "ilev"})
        for varconst in ("area", "landmask", "landfrac", "TLAT"):
            needed.add(varconst)

    return sorted(needed)


def _open_dataset_with_cftime(files, parallel, use_cftime=True, **open_kwargs):
    time_coder = xr.coders.CFDatetimeCoder(use_cftime=use_cftime)
    return xr.open_mfdataset(
        files,
        combine="nested",
        decode_times=time_coder,
        parallel=parallel,
        # All four combine options are stated rather than left to xarray's
        # defaults, which are changing.  compat="equals" is deliberately
        # stricter than the new default: variables that are not concatenated
        # must agree between files, because this is the data the published
        # output is built from.  join="outer" is the present default, stated
        # so that behaviour does not change when xarray's does.
        data_vars="minimal",
        compat="equals",
        coords="all",
        join="outer",
        concat_dim="time",
        **open_kwargs,
    )


def open_native_for_cmip_vars(
    cmip_vars: Sequence[str],
    files: Sequence[Union[str, Path]],
    mapping: Mapping,
    *,
    use_cftime: bool = True,
    parallel: bool = False,
    open_kwargs: Optional[Dict] = None,
) -> xr.Dataset:
    """
    Open timeseries files needed for the requested CMIP variables.

    Parameters
    ----------
    cmip_vars : list of CMIP variable names (e.g., ["tas", "ta"])
    files : list or sequence of native timeseries file paths
                 (e.g., ["/path/atm/hist_monthly/file1.nc",
                         "/path/atm/hist_monthly/file2.nc"])
    mapping : Mapping object that knows how to realize CMIP vars
    use_cftime, parallel : forwarded to xarray.open_mfdataset
    open_kwargs : extra kwargs for open_mfdataset

    Returns
    -------
    xr.Dataset containing only the required variables.
    """
    open_kwargs = dict(open_kwargs or {})
    # Allow cmip_vars to be a single variable (str) or a list
    if not isinstance(cmip_vars, list):
        cmip_vars = [cmip_vars]
    new_cmip_vars = []

    for var in cmip_vars:
        logger.debug("Processing CMIP var; collecting model vars '%s'", var)
        # Check that the time-varying source variables all have matching time
        # series files before doing anything else.  Static grid/cell-measure
        # fields (e.g. 'tarea') are excluded by the mapping since they live
        # inside the data files rather than as their own '*.<name>.*.nc' files.
        check_vars = mapping.timeseries_source_vars(var)
        missing = [
            v
            for v in check_vars
            if not any(_filename_contains_var(p, v) for p in files)
        ]
        if missing:
            # The level is error because the mapping asked for this variable,
            # and the run continues to the next one.
            logger.error(
                "Skipping '%s': no time series files found for source vars %s",
                var,
                missing,
            )
            continue

        rvar = _collect_required_model_vars(mapping, [var])
        logger.debug(
            "Looking for native files for CMIP var '%s' needing model vars: %s",
            var,
            rvar,
        )
        selected = sorted(
            {p for p in files if any(_filename_contains_var(p, v) for v in rvar)}
        )
        if selected:
            new_cmip_vars.append(var)
        else:
            logger.error(
                "Skipping '%s': found in mapping but no time series files match "
                "required model vars %s",
                var,
                rvar,
            )
    required = _collect_required_model_vars(mapping, new_cmip_vars)

    # keep any file that contains ANY of the required model vars as '.var.' in the name
    selected = sorted(
        {str(p) for p in files if any(_filename_contains_var(p, v) for v in required)}
    )
    if not selected:
        logger.debug(
            "no native inputs found for requested CMIP variables: %s", cmip_vars
        )
        return None, None
    if len(required) > 1:
        logger.info(
            "   Merging multiple time series files for each variable: %s", required
        )
        ds_list = []
        for v in required:
            subset = [p for p in selected if _filename_contains_var(p, v)]
            if not subset:
                continue
            ds = _open_dataset_with_cftime(
                subset, parallel, use_cftime=use_cftime, **open_kwargs
            )
            ds_list.append(ds)
        ds = xr.merge(ds_list, compat="override")
    else:
        ds = _open_dataset_with_cftime(
            selected, parallel, use_cftime=use_cftime, **open_kwargs
        )

    for coord in ("lev", "ilev"):
        if coord in ds:
            ds[coord] = (ds[coord] / 1000).assign_attrs(ds[coord].attrs)

    logger.debug("Returning from open_native_for_cmip_vars")
    return ds, new_cmip_vars


def open_native_static(
    cmip_var: str,
    files: Sequence[Union[str, Path]],
    mapping: Mapping,
    *,
    use_cftime: bool = True,
    open_kwargs: Optional[Dict] = None,
):
    """Open the fields a time-invariant CMIP variable needs from a history file.

    Unlike :func:`open_native_for_cmip_vars` this reads raw history files, not
    time series: a field with no time axis never gets a time series file of its
    own, and some (CLM's ZSOI, DZSOI, SUCSAT ...) are only in the first
    history file of a run.  Only the first of ``files`` is read.

    Sources that do carry a time axis (PHIS, LANDFRAC, PCT_LANDUNIT) are
    reduced to their first record, and time is dropped, so the result is
    written without a time axis.

    Returns ``(dataset, [cmip_var])``, or ``(None, None)`` when a source the
    variable needs is not in the file.
    """
    if not files:
        return None, None
    path = files[0]
    time_coder = xr.coders.CFDatetimeCoder(use_cftime=use_cftime)
    ds = xr.open_dataset(path, decode_times=time_coder, **dict(open_kwargs or {}))

    cfg = mapping.get_cfg(cmip_var) or {}
    sources = (
        [cfg["source"]] if cfg.get("source") else list(cfg.get("raw_variables") or [])
    )
    missing = [v for v in sources if v not in ds.variables]
    if missing:
        logger.warning(
            "Skipping '%s': %s not in %s", cmip_var, missing, Path(path).name
        )
        ds.close()
        return None, None

    required = _collect_required_model_vars(mapping, [cmip_var])
    ds = ds[[v for v in required if v in ds.variables]]
    if "time" in ds.dims:
        ds = ds.isel(time=0, drop=True)
    ds = ds.drop_vars(
        [
            v
            for v in ("time", "time_bounds", "time_bnds", "time_bnd")
            if v in ds.variables
        ]
    )

    if "lev" in ds:
        ds["lev"] = ds["lev"] / 1000
    if "ilev" in ds:
        ds["ilev"] = ds["ilev"] / 1000
    logger.info("Read time-invariant inputs for %s from %s", cmip_var, path)
    return ds, [cmip_var]


# ----------------------- realization / vertical -----------------------


def _apply_vertical_if_needed(
    ds_var: xr.Dataset,
    ds_native: xr.Dataset,
    cmip_var: str,
    mapping: Mapping,
    tables_path: Optional[Union[str, Path]],
) -> xr.Dataset:
    """Apply vertical transforms (e.g., plev19) to a single CMIP variable if required."""
    cfg = mapping.get_cfg(cmip_var) or {}
    levels = cfg.get("levels") or {}
    logger.debug("levels for %s: %s", cmip_var, levels)
    if "plev" not in (levels.get("name") or "").lower():
        return ds_var
    if not tables_path:
        raise ValueError("tables_path is required for plev19 vertical interpolation.")

    need = ["PS", "hyam", "hybm", "P0"]
    base = xr.Dataset({k: ds_native[k] for k in need if k in ds_native})

    base[str(cmip_var)] = ds_var[str(cmip_var)]
    logger.debug("Applying plev19 vertical transform for variable: %s", cmip_var)

    v_plev = to_plev(
        ds=base, var=cmip_var, tables_path=tables_path, target=levels.get("name")
    )  # returns dataset with var on 'plev'
    logger.debug("After vertical transform : %s", cmip_var)
    return xr.Dataset({str(cmip_var): v_plev[str(cmip_var)]})


# ----------------------- single / multi var pipeline -----------------------
# pylint: disable=unused-argument


def realize_regrid_prepare(
    resolution: str,
    model: str,
    mapping: Mapping,
    ds_or_glob: Union[str, Path, xr.Dataset],
    cmip_var: str,
    *,
    tables_path: Optional[Union[str, Path]] = None,
    time_chunk: Optional[int] = 12,
    regrid_kwargs: Optional[dict] = None,
    open_kwargs: Optional[dict] = None,
) -> xr.Dataset:
    """Open native (if needed) → realize one CMIP variable → verticalize if needed → regrid to 1°.

    Returns an xr.Dataset with the requested CMIP variable ready for CMOR.
    Ensures hybrid-σ auxiliaries (hyam, hybm, P0, PS, lev/ilev) are present when needed.
    """

    regrid_kwargs = dict(regrid_kwargs or {})
    open_kwargs = dict(open_kwargs or {})
    aux = []

    # 1) Get native dataset
    if isinstance(ds_or_glob, xr.Dataset):
        ds_native = ds_or_glob
    else:
        # Use your existing native opener (don’t add PS here to avoid mapping lookups)
        ds_native = open_native_for_cmip_vars(
            [cmip_var], ds_or_glob, mapping, **open_kwargs
        )
    logger.debug("Opened native dataset with dims: %s", ds_native.dims)

    # 2) Realize the target variable
    ds_v = mapping.realize(ds_native, cmip_var)
    logger.debug("Realized variable '%s' with dims: %s", cmip_var, ds_v.dims)
    da = ds_v if isinstance(ds_v, xr.DataArray) else ds_v[cmip_var]
    if time_chunk and "time" in da.dims:
        da = da.chunk({"time": int(time_chunk)})
    ds_vars = xr.Dataset({cmip_var: da})
    for var in ("landfrac", "area", "landmask", "wet", "TLAT"):
        if var in ds_native and var not in ds_vars:
            logger.debug(
                "Adding auxiliary variable '%s' to dataset for regridding", var
            )
            ds_vars = ds_vars.assign(**{var: ds_native[var]})

    # 3) Check whether hybrid-σ is required
    cfg = mapping.get_cfg(cmip_var) or {}
    logger.debug("Obtaining mapping cfg for %s: %s", cmip_var, cfg)
    levels = cfg.get("levels", {}) or {}
    lev_kind = (levels.get("name") or "").lower()
    is_hybrid = lev_kind in {
        "standard_hybrid_sigma",
        "standard_hybrid_sigma_half",
        "alev",
        "alevel",
        "alevhalf",
    }

    # 4) If hybrid: carry PS in the working dataset (so we can regrid it)
    # and make sure 1-D coefficients are available
    if is_hybrid:
        # PS is on (time,ncol) natively; add it so regridding
        # can produce PS(time,lat,lon)
        if "PS" in ds_native and "PS" not in ds_vars:
            ds_vars = ds_vars.assign(PS=ds_native["PS"])
        aux = [
            nm
            for nm in ("hyai", "hybi", "hyam", "hybm", "P0", "ilev", "lev")
            if nm in ds_native
        ]

    # 5) Apply vertical transform if needed (plev19, etc.).
    #    Single-var helper already takes cfg + tables_path
    logger.debug("Applying vertical handling if needed for variable: %s", cmip_var)
    ds_vert = _apply_vertical_if_needed(
        ds_vars, ds_native, cmip_var, mapping, tables_path=tables_path
    )
    logger.debug("After vertical handling, dataset dims: %s", ds_vert.dims)

    # 6) Regrid (include PS if present)
    names_to_regrid = [str(cmip_var)]
    if is_hybrid and "PS" in ds_vert:
        names_to_regrid.append("PS")

    # 7) Rename levgrnd if present to sdepth
    logger.debug(
        "Checking for 'levgrnd' dimension in variables to regrid. %s", names_to_regrid
    )
    for lev in ("levgrnd", "levsoi"):
        if lev in ds_vert.dims:
            logger.debug("Renaming '%s' dimension to 'sdepth'", lev)
            ds_vert = ds_vert.rename({lev: "sdepth"})
            ds_vert = ds_vert.assign_coords(sdepth=ds_native[lev].values)

    # 8) Regrid to lat/lon
    logger.debug("Calling regrid_to_latlon_ds")
    ds_regr = regrid_to_latlon_ds(
        ds_vert,
        names_to_regrid,
        resolution,
        model,
        time_from=ds_native,
        **regrid_kwargs,
    )
    logger.debug("Regridded dataset dims: %s", ds_regr.dims)
    if aux:
        ds_regr = ds_regr.merge(ds_native[aux], compat="override")

    # 9) For plev39: take zonal mean over lon after regridding to lat/lon.
    if lev_kind == "plev39" and "lon" in ds_regr[str(cmip_var)].dims:
        logger.debug("Applying zonal mean over lon for plev39 variable: %s", cmip_var)
        ds_regr[str(cmip_var)] = ds_regr[str(cmip_var)].mean("lon")

    return ds_regr
