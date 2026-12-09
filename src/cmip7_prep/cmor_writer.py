# pylint: disable=too-many-lines
"""Thin CMOR wrapper used by cmip7_prep.

This module centralizes CMOR session setup and writing so that the rest of the
pipeline can stay xarray-first. It takes the global/dataset attributes as an
in-memory dict (built by ``cmor_utils.build_dataset_cfg``), or, as a fallback, a
dataset JSON path, and creates axes based on the coordinates present in the
provided dataset.
"""

from pathlib import Path
import json
import tempfile

import fcntl
from contextlib import AbstractContextManager, contextmanager
from typing import Any, Optional, Tuple, Union
import datetime as dt

import logging
from functools import lru_cache
import cmor
import netCDF4

import numpy as np
import xarray as xr
from .grids import CICE_BOUNDS_BY_COORD
from .cmor_utils import (
    get_cmor_attr,
    set_cmor_attr,
    encode_time_to_num,
    sigma_mid_and_bounds,
    bounds_from_centers_1d,
    resolve_table_filename,
    filled_for_cmor,
    open_existing_fx,
    roll_for_monotonic_with_bounds,
)

# from .mom6_static import compute_cell_bounds_from_corners

logger = logging.getLogger(__name__)

# An ice thickness category whose maximum is above this is CICE's open top
# category, which it records as 1e+08 m.
OPEN_ICE_CATEGORY_M = 100.0
_LEGACY_GLOBAL_ATTRIBUTES = (
    "branch_method",
    "grid",
    "member_id",
    "source_type",
    "sub_experiment_id",
    "sub_experiment",
)


def iceband_values_and_bounds(ncat) -> Tuple[np.ndarray, np.ndarray]:
    """Return the iceband axis values and cell bounds for CICE's categories.

    CICE's NCAT holds each ice thickness category's maximum thickness in
    metres, so the cell edges are 0 followed by those maxima.  iceband in
    CMIP7_coordinate.json has must_have_bounds, so the bounds go to cmor.axis
    with the values.

    A category's value is the middle of its bounds.  CICE leaves the thickest
    category open and records its maximum as 1e+08, which puts that middle at
    5e+07, so the open category takes its lower bound as its value instead.

    >>> values, bounds = iceband_values_and_bounds([0.6445072, 1.391433, 1e08])
    >>> bounds[2]
    array([1.391433e+00, 1.000000e+08])
    >>> float(values[2])
    1.391433
    """
    maxima = np.asarray(ncat, dtype="f8")
    if maxima.ndim != 1:
        raise ValueError(
            f"NCAT must have one dimension, nc, and has shape {maxima.shape}."
        )
    edges = np.concatenate(([0.0], maxima))
    bounds = np.column_stack((edges[:-1], edges[1:]))
    values = bounds.mean(axis=1)
    open_category = bounds[:, 1] > OPEN_ICE_CATEGORY_M
    values[open_category] = bounds[open_category, 0]
    return values, bounds


@lru_cache(maxsize=None)
def _load_table_json(path: str) -> dict:
    """Read and cache a CMOR table JSON, so it is parsed once per table."""
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


DatasetJsonLike = Union[str, Path, AbstractContextManager]


def _horizontal_only(da_coord: xr.DataArray, keep) -> xr.DataArray:
    """Reduce a grid coordinate to only the dimensions in ``keep``.

    Any other dimension (e.g. a stray ``time`` that rode along when coordinate
    variables were concatenated during a multi-file merge) is collapsed by
    taking its first index.  Used to keep the static CICE grid coordinates
    (TLAT/TLON and their vertex bounds) at their expected 2-D/3-D shape before
    ``cmor.grid``.  A no-op when no extra dimensions are present.
    """
    extra = [d for d in da_coord.dims if d not in keep]
    if extra:
        da_coord = da_coord.isel({d: 0 for d in extra})
    return da_coord


# ---------------------------------------------------------------------
# CMOR session
# ---------------------------------------------------------------------

# One unit of time is written differently in different places: a year is
# "common_year" in a CISM units string but "year" in a time_period_freq
# attribute.  Each variant maps to a single name below, so that the unit a
# period is given in can be compared with the unit an axis counts in.
_TIME_UNIT_NAMES = {
    "common_year": "year",
    "common_years": "year",
    "year": "year",
    "years": "year",
    "month": "month",
    "months": "month",
    "day": "day",
    "days": "day",
    "hour": "hour",
    "hours": "hour",
}


def _time_unit_name(word: str) -> str | None:
    """Return the one name for a unit of time, or None if it is unrecognised."""
    return _TIME_UNIT_NAMES.get(str(word).strip().lower())


def period_in_axis_units(dataset, units: str) -> float | None:
    """Return the averaging period, in the unit the time axis counts in.

    The model records its averaging period in a ``time_period_freq``
    attribute, written as a unit and a count: ``"year_1"`` for an annual mean,
    ``"month_1"`` for a monthly one.  The time axis counts in a unit of its
    own, named at the start of its units string -- ``"common_year since
    0000-01-01"`` counts in years.

    The period is returned only when those two units are the same, since
    converting between them is not always possible: a year is 360, 365 or
    365.25 days depending on the calendar, and a month has no fixed length at
    all.  Anything else returns None, leaving the caller to say so rather than
    record a period the data does not have.
    """
    period = getattr(dataset, "attrs", {}).get("time_period_freq")
    if not period or not units:
        return None

    name, separator, count = str(period).strip().rpartition("_")
    if not separator or not count.isdigit():
        return None

    period_unit = _time_unit_name(name)
    axis_unit = _time_unit_name(str(units).split()[0])
    if period_unit is None or period_unit != axis_unit:
        return None
    return float(count)


def is_latitude(da) -> bool:
    """Return whether a variable is a latitude coordinate."""
    attrs = getattr(da, "attrs", {})
    return attrs.get("standard_name") == "latitude" or str(
        attrs.get("units", "")
    ).startswith("degrees_north")


def is_longitude(da) -> bool:
    """Return whether a variable is a longitude coordinate."""
    attrs = getattr(da, "attrs", {})
    return attrs.get("standard_name") == "longitude" or str(
        attrs.get("units", "")
    ).startswith("degrees_east")


def horizontal_coords_of(dataset, var_da, fallback_lat, fallback_lon):
    """Return the latitude and longitude a variable is actually defined on.

    This matters on a staggered grid: CICE writes velocities on the B-grid
    velocity point, so siu and siv are on ULAT/ULON while the thermodynamic
    fields are on TLAT/TLON.  Taking the centre for everything put the
    velocities in the wrong place.

    The variable's own coordinates are used, wherever they are to be found --
    attached to it, or named in a ``coordinates`` attribute.  Which of the two
    depends on how the file was opened.  They are identified by their CF
    attributes rather than by name, so the names need not be known here, and
    the given fallback is used when neither yields a pair.
    """
    # The 'coordinates' attribute is what distinguishes the grid points.  The
    # coordinates xarray attaches cannot: TLAT and ULAT have the same dimensions,
    # so every variable on (nj, ni) carries both.  xarray moves the attribute
    # into encoding when it decodes coordinates, so look in both places.
    named = str(
        getattr(var_da, "attrs", {}).get("coordinates")
        or getattr(var_da, "encoding", {}).get("coordinates")
        or ""
    ).split()
    candidates = [dataset[name] for name in named if name in dataset]

    # Only if the variable names none: anything attached will at least be a
    # coordinate of the right shape.
    if not candidates:
        candidates = list(getattr(var_da, "coords", {}).values())

    lat = next((da for da in candidates if is_latitude(da)), None)
    lon = next((da for da in candidates if is_longitude(da)), None)
    if lat is None or lon is None:
        return fallback_lat, fallback_lon
    return lat, lon


def vertex_bounds_of(dataset, coord, coord_name: str):
    """Return the vertex bounds of a coordinate, or None if the file has none.

    The coordinate's own ``bounds`` attribute is used when present.  Otherwise a
    name built from the coordinate is tried -- CICE writes ULAT's bounds as
    ``latu_bounds`` -- and nothing else: bounds from another grid point would
    pair cell corners with the wrong cell centres.
    """
    named = getattr(coord, "attrs", {}).get("bounds")
    if isinstance(named, str) and named in dataset:
        return dataset[named]
    for candidate in (
        CICE_BOUNDS_BY_COORD.get(coord_name.upper()),
        f"{coord_name}_bnds",
        f"{coord_name.lower()}_bounds",
    ):
        if candidate and candidate in dataset:
            return dataset[candidate]
    return None


def pressure_values_in_pa(value: xr.DataArray, name: str) -> np.ndarray:
    """Return pressure values in Pa, rejecting undeclared or unsupported units."""
    units = str(value.attrs.get("units", "")).strip().lower()
    factors = {
        "pa": 1.0,
        "hpa": 100.0,
        "mb": 100.0,
        "mbar": 100.0,
        "millibar": 100.0,
        "kpa": 1000.0,
    }
    if units not in factors:
        raise ValueError(
            f"{name} must declare pressure units in Pa, hPa, mb/mbar, or kPa; "
            f"found {units!r}."
        )
    return np.asarray(value.values, dtype="f8") * factors[units]


def hybrid_reference_pressure_in_pa(dataset: xr.Dataset) -> float:
    """Return a scalar hybrid-coordinate reference pressure in Pa.

    CAM normally supplies ``P0`` as a scalar coordinate or global attribute,
    but some history outputs contain only the hybrid coefficients.  In the
    latter case CAM's standard reference pressure is 100000 Pa.
    """
    for name in ("P0", "p0"):
        if name in dataset:
            values = pressure_values_in_pa(dataset[name], name)
            if values.size != 1:
                raise ValueError(f"{name} must be scalar, got shape {values.shape}.")
            return float(values.item())

    for name in ("P0", "p0"):
        if name in dataset.attrs:
            try:
                return float(dataset.attrs[name])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"{name} global attribute must be a scalar pressure in Pa"
                ) from exc

    logger.debug("P0 is absent; using CAM's default reference pressure of 100000 Pa")
    return 100000.0


def _append_external_variable(output: netCDF4.Dataset, name: str) -> None:
    """Add a variable name to the CF ``external_variables`` attribute."""
    existing = (
        str(output.getncattr("external_variables"))
        if "external_variables" in output.ncattrs()
        else ""
    )
    names = existing.split()
    if name not in names:
        names.append(name)
        output.setncattr("external_variables", " ".join(names))


def normalize_written_cf_metadata(
    path: Path,
    *,
    variable_id: str,
    table_path: Path | str,
    branded_name: str,
    atmospheric_area_name: str = "areacella_ti-u-hxy-u",
) -> None:
    """Repair metadata that CMOR or the table can omit from hybrid output.

    CMOR converts coefficient units from ``1`` to an empty UDUNITS expression,
    then writes no ``units`` attribute.  Compliance checkers need the explicit
    CF dimensionless unit on those formula coefficients.  CMOR also copies
    coordinate attributes to bounds variables; CF recommends that bounds do not
    repeat ``standard_name`` or ``units``.
    """
    try:
        table = _load_table_json(str(table_path))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not read CMOR table {table_path}") from exc

    entry = (table.get("variable_entry") or {}).get(branded_name, {})

    with netCDF4.Dataset(path, mode="a") as output:
        coefficient_names = ("a", "b", "a_bnds", "b_bnds")
        for name in coefficient_names:
            if name in output.variables:
                output[name].units = "1"

        for coordinate in output.variables.values():
            bounds_name = (
                coordinate.getncattr("bounds")
                if "bounds" in coordinate.ncattrs()
                else None
            )
            if not isinstance(bounds_name, str) or bounds_name not in output.variables:
                continue
            bounds = output[bounds_name]
            if "formula_terms" in bounds.ncattrs():
                for attribute in ("standard_name", "units"):
                    if attribute in bounds.ncattrs():
                        bounds.delncattr(attribute)

        data_var = output.variables.get(variable_id)
        if data_var is None:
            return

        cell_measures = entry.get("cell_measures")
        realm = str(entry.get("modeling_realm") or Path(table_path).stem)
        is_atmospheric = realm.removeprefix("CMIP7_").split()[0] == "atmos"
        if (
            not cell_measures
            and is_atmospheric
            and {"lat", "lon"}.issubset(data_var.dimensions)
        ):
            cell_measures = f"area: {atmospheric_area_name}"

        if cell_measures:
            data_var.setncattr("cell_measures", str(cell_measures))
            measure_names = str(cell_measures).split()[1::2]
            for measure_name in measure_names:
                if measure_name not in output.variables:
                    _append_external_variable(output, measure_name)


class CmorSession(
    AbstractContextManager
):  # pylint: disable=too-many-instance-attributes
    """Context manager for CMOR sessions.

    Parameters
    ----------
    tables_root : str or Path
        Directory containing CMOR tables and tables-csv directories with JSONs
           (e.g., CMIP6_*.json or CMIP7_*.json).
    dataset_attrs : dict, optional
        Global/dataset attributes to write, typically produced by
        ``cmor_utils.build_dataset_cfg``.  Preferred over ``dataset_json``.
    dataset_json : str or Path, optional
        Path to a cmor_dataset.json with the experiment/source metadata; a
        fallback for callers that still carry a file.
    """

    def __init__(
        self,
        *,
        tables_root: Path | str,
        dataset_attrs: dict[str, Any] | None = None,
        dataset_json: Optional[DatasetJsonLike] = None,
        tracking_prefix: str | None = None,
        # NEW: one log per run (session)
        log_dir: Path | str | None = None,
        log_name: str | None = None,
        outdir: Path | str | None = None,
        ice_sheet: str | None = None,
        realm: str | None = None,
    ) -> None:
        self.tables_root = tables_root
        self.dataset_attrs = dict(dataset_attrs or {})
        self.dataset_json = dataset_json
        self._dataset_json_cm = None
        self.tracking_prefix = tracking_prefix
        # Ice sheet ('gris'/'ais') selecting the CISM map projection; only used
        # for the native land-ice grid (see _define_cism_grid).
        self._ice_sheet = ice_sheet
        self._realm = realm
        # logging config
        self._log_dir = Path(log_dir) if log_dir is not None else None
        self._log_name = log_name
        self._log_path: Path | None = None
        self._pending_ps = None
        self.primarytable: Optional[str] = None
        self.currenttable: Optional[str] = None
        self._outdir = Path(outdir or "./CMIP7").resolve()
        self._outdir.mkdir(parents=True, exist_ok=True)
        self._fx_written: set[str] = (
            set()
        )  # remembers which fx vars were written this run
        self._fx_cache: dict[str, xr.DataArray] = (
            {}
        )  # regridded fx fields cached in-memory

        # Attach grid mapping attribute to variable if ocean

    def __enter__(self) -> "CmorSession":
        # Resolve logfile path if requested
        if self._log_dir is not None:
            ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            fname = self._log_name or f"cmor_{ts}.log"
            self._log_dir.mkdir(parents=True, exist_ok=True)
            self._log_path = (self._log_dir / fname).resolve()

        # Setup CMOR; pass logfile if CMOR supports it, else fall back
        try:
            if self._log_path is not None:
                logger.info("CMOR logfile: %s", self._log_path)
                cmor.setup(
                    inpath=str(self.tables_root / "tables"),
                    netcdf_file_action=getattr(
                        cmor, "CMOR_REPLACE_4", getattr(cmor, "CMOR_REPLACE", 4)
                    ),
                    set_verbosity=cmor.CMOR_NORMAL,
                    logfile=str(self._log_path),  # supported by newer CMOR builds
                )
            else:
                cmor.setup(
                    inpath=str(self.tables_root / "tables"),
                    netcdf_file_action=getattr(
                        cmor, "CMOR_REPLACE_4", getattr(cmor, "CMOR_REPLACE", 4)
                    ),
                    set_verbosity=cmor.CMOR_NORMAL,
                )
        except TypeError:
            # Older CMOR with no 'logfile' kw
            cmor.setup(
                inpath=str(self.tables_root / "tables"),
                netcdf_file_action=getattr(
                    cmor, "CMOR_REPLACE_4", getattr(cmor, "CMOR_REPLACE", 4)
                ),
                set_verbosity=cmor.CMOR_NORMAL,
            )
            # best-effort fallback setter
            for name in ("set_logfile", "setLogFile", "set_log_file", "setLogfile"):
                if self._log_path is not None and hasattr(cmor, name):
                    getattr(cmor, name)(str(self._log_path))
                    break

        # Resolve the dataset attributes: the in-memory dict is preferred; a
        # dataset_json path remains as a fallback for callers that still have a
        # file.  Either way CMOR is fed a temp JSON, since cmor.dataset_json
        # must be called to load the CV before any variable is defined.
        if self.dataset_attrs:
            cfg = dict(self.dataset_attrs)
        elif self.dataset_json is not None:
            dj = self.dataset_json
            if isinstance(dj, (str, Path)):
                p = Path(dj)
            else:
                # caller passed a context manager directly
                self._dataset_json_cm = dj
                p = dj.__enter__()  # ← ENTER the CM, get a Path
            logger.debug("CMOR JSON dataset: %s", p)
            with open(p, encoding="utf-8") as f:
                cfg = json.load(f)
        else:
            raise ValueError(
                "CmorSession requires either dataset_attrs or dataset_json"
            )
        cfg["outpath"] = str(self._outdir)
        tmp = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        json.dump(cfg, tmp)
        tmp.close()
        if not Path(tmp.name).exists():
            raise FileNotFoundError(f"Temporary dataset_json not found: {tmp.name}")
        cmor.dataset_json(str(tmp.name))
        logger.debug("CMOR dataset_json loaded from: %s", tmp.name)
        try:
            prod = cmor.get_cur_dataset_attribute("product")  # type: ignore[attr-defined]
        except Exception:  # pylint: disable=broad-except
            prod = None
        if prod != "model-output":
            cmor.set_cur_dataset_attribute("product", "model-output")

        # long paragraph; split to keep lines < 100
        inst = get_cmor_attr("institution_id") or "NCAR"
        cmor.set_cur_dataset_attribute("institution_id", inst)
        # Tell CMOR how to build tracking_id; let CMOR generate it
        prefix = get_cmor_attr("tracking_prefix")
        if not (isinstance(prefix, str) and prefix.startswith("hdl:")):
            set_cmor_attr("tracking_prefix", "hdl:21.14107")

        # If a non-handle tracking_id snuck in (e.g., bare UUID from JSON), clear it
        tid = get_cmor_attr("tracking_id")
        if isinstance(tid, str) and not tid.startswith("hdl:21.14107"):
            set_cmor_attr(
                "tracking_id", ""
            )  # empty lets CMOR regenerate from tracking_prefix

        # Default region to "glb"; overridden per-variable in cmor_driver.py for NH/SH variants
        cmor.set_cur_dataset_attribute("region", "glb")

        # A session is open from here on.  Python calls __exit__ only when
        # __enter__ has returned, so anything failing below would leave the
        # session open with nothing to close it.  CMOR allows one session per
        # process and the pool gives each worker variable after variable, so a
        # single leak makes every later variable in that worker fail with
        # "Problem with 'cmor.setup'".
        try:
            logger.debug("set _controlled_vocabulary_file:")
            cmor.set_cur_dataset_attribute(
                "_controlled_vocabulary_file", str("../tables-cvs/cmor-cvs.json")
            )
            logger.debug("set _axis_entry_file:")
            cmor.set_cur_dataset_attribute("_AXIS_ENTRY_FILE", "CMIP7_coordinate.json")
            logger.debug("set _formula_var_file:")
            cmor.set_cur_dataset_attribute(
                "_FORMULA_VAR_FILE", "CMIP7_formula_terms.json"
            )
        except BaseException:
            try:
                cmor.close()
            except Exception:  # pylint: disable=broad-except
                # Already unusable; the original failure is the one to report.
                pass
            raise
        logger.debug("CMOR session initialized")
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            cmor.close()  # or your per-var close logic
        finally:
            if self._dataset_json_cm is not None:
                # Close the context manager we entered in __enter__
                self._dataset_json_cm.__exit__(exc_type, exc, tb)
                self._dataset_json_cm = None

    # -------------------------
    # internal helpers
    # -------------------------
    @staticmethod
    def _time_axis_entry(table_path: str, var_name: str) -> str | None:
        """Return the time axis CMOR requires for this variable, or None if it has none.

        CMIP tables use several time axes and they are not interchangeable:
        ``time`` for period means, ``time1`` for instantaneous values,
        ``time2``/``time3`` for climatologies, ``time4`` for daily statistics.
        Only ``time1`` is defined without bounds.

        Read from the table rather than inferred from the branded name, since
        the table is what CMOR validates against.  None means the variable has
        no time axis.
        """
        try:
            table = _load_table_json(str(table_path))
        except Exception as exc:  # pylint: disable=broad-except
            logger.warning(
                "Could not read table %s to determine the time axis for %s (%s); "
                "falling back to 'time'",
                table_path,
                var_name,
                exc,
            )
            return "time"

        entry = (table.get("variable_entry") or {}).get(var_name)
        if entry is None:
            logger.warning(
                "Variable %s not found in table %s; falling back to a 'time' axis",
                var_name,
                table_path,
            )
            return "time"

        dims = entry.get("dimensions") or []
        if isinstance(dims, str):
            dims = dims.split()
        for dim in dims:
            if dim.startswith("time"):
                return dim
        return None

    @staticmethod
    def _positive_entry(table_path: str, var_name: str) -> str | None:
        """Return the 'positive' value the CMOR table gives this variable.

        'positive' says which direction a flux is measured in.  CMOR compares
        what we declare against the table and flips the sign of the data if
        they disagree, so this has to match unless we mean to override it.

        None means the table gives no value, which is the case for anything
        that is not a flux.
        """
        try:
            table = _load_table_json(str(table_path))
        except Exception as exc:  # pylint: disable=broad-except
            logger.warning(
                "Could not read table %s for the 'positive' value of %s (%s)",
                table_path,
                var_name,
                exc,
            )
            return None
        entry = (table.get("variable_entry") or {}).get(var_name) or {}
        return entry.get("positive") or None

    @staticmethod
    def table_path(tables_root: Path, key: str) -> str:
        """Resolve the CMOR table file for a key.

        The single place that decides where tables live.  Both the load into
        CMOR and any reading of the JSON ourselves go through here, so the two
        cannot end up looking at different files and disagreeing about what a
        variable requires.
        """
        return resolve_table_filename(Path(tables_root) / "tables", key)

    def load_table(self, tables_root: Path, key: str) -> dict:
        """Load CMOR table JSON for a given key by searching common patterns."""
        if key == self.currenttable:
            return {}  # already loaded
        table_filename = self.table_path(tables_root, key)
        self.currenttable = key
        logger.debug("Loading CMOR table for key '%s': %s", key, table_filename)
        return cmor.load_table(table_filename)

    def _define_mom6_grid(self, ds, var_name, var_da, var_dims):
        """Register a MOM6 (xh/yh) curvilinear grid as 1D latitude/longitude axes.

        Reads cell centers from the packaged ocean_geometry.nc, rolls longitude for
        monotonicity, renames the native xh/yh (or xq/yq) dims to longitude/latitude,
        and returns (i_id, j_id, var_da, var_dims) with the updated DataArray/dims.
        """
        logger.debug(
            "[CMOR axis debug] Defining unstructured grid for variable %s.",
            var_name,
        )
        geo_path = Path(__file__).parent.parent.parent / "data" / "ocean_geometry.nc"
        if not geo_path.exists():
            raise FileNotFoundError(f"Expected geometry file not found: {geo_path}")
        ds_geo = xr.open_dataset(geo_path)
        if "xh" in var_dims:
            lon_raw = np.mod(ds_geo["lonh"].values, 360.0)
        else:
            lon_raw = np.mod(ds_geo["lonq"].values, 360.0)
        lon_bnds_raw = bounds_from_centers_1d(lon_raw, "lon")
        lon_vals_1d, lon_bnds, shift = roll_for_monotonic_with_bounds(
            lon_raw, lon_bnds_raw
        )
        if "yh" in var_dims:
            lat_vals_1d = ds_geo["lath"].values
        elif "yq" in var_dims:
            lat_vals_1d = ds_geo["latq"].values
        else:
            raise KeyError("Expected 'yh' or 'yq' dimension for latitude not found.")
        # Fix first and last bounds to wrap correctly at the dateline
        if lon_bnds.shape[0] > 1:
            if lon_bnds[0, 0] > 0.0:
                lon_bnds[0, 0] = 0.0
                lon_bnds[-1, 1] = 360.0
            lon_bnds[0, 1] = lon_bnds[1, 0]
        i_id = cmor.axis(
            table_entry="latitude",
            units="degrees_north",
            coord_vals=lat_vals_1d,
            cell_bounds=bounds_from_centers_1d(lat_vals_1d, "lat"),
        )
        j_id = cmor.axis(
            table_entry="longitude",
            units="degrees_east",
            coord_vals=lon_vals_1d,
            cell_bounds=lon_bnds,
        )
        for dim in ("xh", "xq", "yh", "yq"):
            if dim in var_dims:
                logger.debug("[CMOR axis debug] renaming dim %s", dim)
                if dim in ["xh", "xq"]:
                    if dim == "xh":
                        ds[str(var_name)] = var_da.roll(xh=-shift, roll_coords=True)
                    elif dim == "xq":
                        ds[str(var_name)] = var_da.roll(xq=-shift, roll_coords=True)
                    ds[str(var_name)] = ds[str(var_name)].rename({dim: "longitude"})
                if dim in ["yh", "yq"]:
                    ds[str(var_name)] = ds[str(var_name)].rename({dim: "latitude"})

        var_da = ds[str(var_name)]
        var_dims = list(var_da.dims)
        return i_id, j_id, var_da, var_dims

    def _define_cice_grid(self, ds, var_name, var_da):
        """Register a native CICE (nj, ni) tripole grid via cmor.grid().

        The CICE grid is logically-rectangular and staggered: each point carries
        its own latitude, longitude and vertex bounds inline -- TLAT/TLON with
        latt_bounds/lont_bounds at the cell centre, ULAT/ULON with
        latu_bounds/lonu_bounds at the velocity point, all of shape
        (nj, ni, nvertices) for the bounds.  The variable's own 'coordinates'
        attribute says which point it is on, and that pair is what the grid is
        defined from.

        Defines i_index/j_index axes from the CMIP7 grids table and returns the
        resulting grid id, which stands in for both the nj and ni dimensions.
        """
        logger.debug(
            "[CMOR axis debug] Defining native CICE (nj, ni) grid for %s.",
            var_name,
        )
        nj = var_da.sizes["nj"]
        ni = var_da.sizes["ni"]

        def _coord(dsi, *names):
            for nm in names:
                if nm in dsi.coords:
                    return dsi.coords[nm]
                if nm in dsi:
                    return dsi[nm]
            return None

        centre_lat = _coord(ds, "TLAT", "tlat", "lat", "latitude")
        centre_lon = _coord(ds, "TLON", "tlon", "lon", "longitude")

        # Which point of the staggered grid this variable is on comes from its
        # own 'coordinates' attribute: the velocities are on the B-grid velocity
        # point (ULAT/ULON), the thermodynamic fields on the centre (TLAT/TLON).
        # Taking the centre for everything put siu and siv in the wrong place.
        grid_lat, grid_lon = horizontal_coords_of(ds, var_da, centre_lat, centre_lon)
        if grid_lat is None or grid_lon is None:
            raise KeyError(
                "CICE native grid requires latitude/longitude coordinates in "
                f"the dataset for variable '{var_name}'."
            )
        logger.debug(
            "[CMOR axis debug] %s is on %s/%s",
            var_name,
            getattr(grid_lat, "name", "?"),
            getattr(grid_lon, "name", "?"),
        )

        lat_bnds_da = vertex_bounds_of(ds, grid_lat, str(getattr(grid_lat, "name", "")))
        lon_bnds_da = vertex_bounds_of(ds, grid_lon, str(getattr(grid_lon, "name", "")))
        if lat_bnds_da is None or lon_bnds_da is None:
            raise KeyError(
                "CICE native grid requires latitude/longitude vertex bounds "
                f"for {getattr(grid_lat, 'name', '?')}/{getattr(grid_lon, 'name', '?')} "
                f"(e.g. latt_bounds/lont_bounds) for variable '{var_name}'. "
                "Bounds from another grid point are not substituted: they would "
                "pair cell corners with the wrong cell centres."
            )

        # The horizontal grid is static.  During the multi-file merge, xarray
        # (opened with coords="all") concatenates coordinate variables along
        # 'time', so TLAT/TLON -- which are coordinates via the field's
        # 'coordinates' attribute -- can arrive as (time, nj, ni) instead of
        # (nj, ni).  cmor.grid then rejects the 3-D latitude with "latitude's
        # rank does not match number of axes passed via axis_ids".  Collapse any
        # non-horizontal dimension (e.g. time) by taking the first index, since
        # the grid geometry does not vary in time.
        grid_lat = _horizontal_only(grid_lat, ("nj", "ni"))
        grid_lon = _horizontal_only(grid_lon, ("nj", "ni"))
        # vertex bounds keep their trailing vertices dim in addition to nj, ni
        lat_bnds_da = _horizontal_only(
            lat_bnds_da, ("nj", "ni") + lat_bnds_da.dims[-1:]
        )
        lon_bnds_da = _horizontal_only(
            lon_bnds_da, ("nj", "ni") + lon_bnds_da.dims[-1:]
        )

        lat_vals = np.asarray(grid_lat.values, dtype="f8")
        lon_vals = np.mod(np.asarray(grid_lon.values, dtype="f8"), 360.0)
        lat_vert = np.asarray(lat_bnds_da.values, dtype="f8")
        lon_vert = np.mod(np.asarray(lon_bnds_da.values, dtype="f8"), 360.0)

        # Define the index axes and the grid against the CMIP7 grids table.
        self.load_table(self.tables_root, "grids")
        j_id = cmor.axis(
            table_entry="j_index",
            units="1",
            coord_vals=np.arange(nj, dtype="i4"),
        )
        i_id = cmor.axis(
            table_entry="i_index",
            units="1",
            coord_vals=np.arange(ni, dtype="i4"),
        )
        return cmor.grid(
            axis_ids=[j_id, i_id],
            latitude=lat_vals,
            longitude=lon_vals,
            latitude_vertices=lat_vert,
            longitude_vertices=lon_vert,
        )

    def _define_iceband(self, ds: xr.Dataset) -> int:
        """Register the iceband axis from CICE's ice thickness categories.

        CICE writes siitdconc, siitdsnconc, siitdsnthick and siitdthick on the
        dimension nc, one value per ice thickness category, and records the
        categories in NCAT.
        """
        if "NCAT" not in ds:
            raise KeyError(
                "The iceband axis is built from CICE's NCAT variable, which is "
                "not in the dataset."
            )
        # NCAT is one of the field's coordinates, so the multi-file merge can
        # give it a time dimension.  The categories do not change in time.
        ncat = _horizontal_only(ds["NCAT"], ("nc",))
        values, bounds = iceband_values_and_bounds(ncat.values)
        logger.debug("Setting iceband axis with bounds %s", bounds.tolist())
        return cmor.axis(
            table_entry="iceband",
            units="m",
            coord_vals=values,
            cell_bounds=bounds,
        )

    def _define_cism_grid(self, ds, var_name, var_da):
        """Register a native CISM (land-ice) projected grid via cmor.grid().

        CISM history files carry only Cartesian x/y coordinates in metres
        (``x1``/``y1`` scalar grid or ``x0``/``y0`` velocity grid) and no
        latitude/longitude.  The x/y are georeferenced to lat/lon (plus corner
        vertices) with the ice sheet's map projection (see
        ``cism_grid.project_xy_to_latlon``), then the grid is defined against the
        CMIP7 grids table's ``x``/``y`` projection axes.  The returned grid id
        stands in for both horizontal dimensions.
        """
        # Local import: only the land-ice realm needs the projection helper.
        from cmip7_prep.cism_grid import (  # pylint: disable=import-outside-toplevel
            project_xy_to_latlon,
        )

        if "x1" in var_da.dims and "y1" in var_da.dims:
            xname, yname = "x1", "y1"
        elif "x0" in var_da.dims and "y0" in var_da.dims:
            xname, yname = "x0", "y0"
        else:
            raise KeyError(
                f"CISM native grid: variable '{var_name}' has neither x1/y1 nor "
                f"x0/y0 dims; got {tuple(var_da.dims)}."
            )

        if self._ice_sheet is None:
            raise ValueError(
                "CISM native grid requires an ice sheet to select the projection; "
                "pass ice_sheet='gris' or 'ais' to CmorSession."
            )

        def _coord(dsi, nm):
            if nm in dsi.coords:
                return dsi.coords[nm]
            if nm in dsi:
                return dsi[nm]
            raise KeyError(
                f"CISM native grid: missing projected coordinate '{nm}' for "
                f"variable '{var_name}'."
            )

        x = np.asarray(_coord(ds, xname).values, dtype="f8")
        y = np.asarray(_coord(ds, yname).values, dtype="f8")
        grid = project_xy_to_latlon(x, y, self._ice_sheet)

        logger.debug(
            "[CMOR axis debug] Defining native CISM grid for %s on (%s=%d, %s=%d), "
            "ice_sheet=%s",
            var_name,
            yname,
            y.size,
            xname,
            x.size,
            self._ice_sheet,
        )

        self.load_table(self.tables_root, "grids")
        x_id = cmor.axis(table_entry="x", units="m", coord_vals=x)
        y_id = cmor.axis(table_entry="y", units="m", coord_vals=y)
        return cmor.grid(
            axis_ids=[y_id, x_id],
            latitude=grid.lat,
            longitude=grid.lon,
            latitude_vertices=grid.lat_vertices,
            longitude_vertices=grid.lon_vertices,
        )

    def _define_axes(
        self, ds: xr.Dataset, vdef: any, branded_name: str = ""
    ) -> list[int]:
        """Define CMOR axis IDs for the variable in ds according to the CMOR tables.

        Rules:
        - time: numeric coord + optional bounds
        - horizontal: table_entry='latitude'/'longitude', with bounds (synth if missing)
        - hybrid sigma: table_entry='alev' defined by length only (+ z-factors a, b, p0, ps)
        - pressure levels: table_entry='plev' with coord_vals (+ optional bounds)
        - axis_ids order MUST match the order of ds[vdef.name].dims
        """

        # ---- helpers ----
        def _get_time_and_bounds(dsi: xr.Dataset, want_bounds: bool = True):
            # want_bounds is False for 'time1', which takes no bounds; reading
            # or synthesizing them would only be to discard them.
            logger.debug("Defining time axis")
            time_da = (
                dsi.coords["time"]
                if "time" in dsi.coords
                else (dsi["time"] if "time" in dsi else None)
            )
            if time_da is None:
                return None, None, None
            logger.debug("Found time coordinate: %s", time_da.name)
            # get time units
            units = time_da.attrs.get(
                "units", time_da.encoding.get("units", "days since 1850-01-01")
            )
            # get calendar - spinup run calendar adjustment
            cal = time_da.attrs.get(
                "calendar", time_da.encoding.get("calendar", "noleap")
            )
            # CMOR's CDMS/cdtime cannot parse some UDUNITS time periods -- e.g.
            # CISM's yearly output uses 'common_years'/'common_year', which
            # raises "invalid units = common_year".  When the period is not one
            # CDMS accepts, re-express the axis as 'days since <ref>'.  The time
            # values are decoded (cftime), so re-encoding to days is exact; the
            # reference date is preserved from the original units.
            _cdms_periods = (
                "day",
                "days",
                "hour",
                "hours",
                "minute",
                "minutes",
                "second",
                "seconds",
            )
            if " since " in units:
                _period, _ref = units.split(" since ", 1)
            else:
                _period, _ref = units, "1850-01-01"
            if _period.strip().lower() not in _cdms_periods:
                new_units = f"days since {_ref.strip()}"
                logger.info(
                    "Re-expressing time units %r as %r for CMOR", units, new_units
                )
                units = new_units
            logger.debug("Time units: %s calendar: %s", units, cal)
            tvals = encode_time_to_num(time_da, units, cal)
            bname = time_da.attrs.get("bounds")

            # set time bounds
            tb = (
                dsi[bname]
                if isinstance(bname, str) and bname in dsi
                else (
                    dsi["time_bounds"]
                    if "time_bounds" in dsi
                    else (dsi["time_bnds"] if "time_bnds" in dsi else None)
                )
            )
            if not want_bounds:
                return tvals, None, str(units)
            tbnum = encode_time_to_num(tb, units, cal) if tb is not None else None

            # If CISM land-ice output carries no time bounds, it is built
            # from the time values: each period is taken to END at its own time
            # value, which is how the output is labelled -- a file stamped 1527
            # holds the mean for 1526.
            #
            # Only land ice is treated this way.  Every other component writes
            # bounds, so their absence means something went wrong earlier and is
            # reported rather than papered over.
            if tbnum is None and tvals is not None and self._realm != "landIce":
                raise ValueError(
                    f"Time coordinate has no bounds and realm is "
                    f"{self._realm!r}, which is expected to write them. "
                    "Check the history files and the time series built from "
                    "them; bounds are only synthesized for landIce."
                )
            if tbnum is None and tvals is not None and np.size(tvals) >= 1:
                t = np.asarray(tvals, dtype="f8").reshape(-1)
                left = None
                if t.size >= 2:
                    # Each period starts where the previous one ended; the
                    # first is extrapolated back by its own length.
                    left = np.empty_like(t)
                    left[1:] = t[:-1]
                    left[0] = t[0] - (t[1] - t[0])
                else:
                    period = period_in_axis_units(dsi, units)
                    if period is None:
                        logger.warning(
                            "time coordinate has no bounds, a single step, and "
                            "no usable time_period_freq attribute; CMOR will "
                            "reject the axis if the table requires bounds"
                        )
                    else:
                        left = np.array([t[0] - period], dtype="f8")
                if left is not None:
                    tbnum = np.column_stack([left, t])
                    logger.info(
                        "time coordinate had no bounds; synthesized %d, each "
                        "ending at its time value",
                        tbnum.shape[0],
                    )

            return tvals, tbnum, str(units)

        def _get_1d_with_bounds(dsi: xr.Dataset, name: str, units_default: str):
            da = dsi.coords[name] if name in dsi.coords else dsi[name]
            vals = np.asarray(da.values, dtype="f8")
            units = da.attrs.get("units", units_default)
            # Compute bounds
            bnds = bounds_from_centers_1d(vals, name)
            # For longitude, ensure monotonicity and alignment
            if name == "lon":
                vals, bnds, _ = roll_for_monotonic_with_bounds(vals, bnds)
            return vals, bnds, units

        logger.debug("Defining CMOR axes for variable: %s", vdef.name)
        axes_ids = []
        var_name = getattr(vdef, "name", None)
        if var_name is None or var_name not in ds:
            var_name = getattr(vdef, "branded_variable_name", None)
            if var_name is None or var_name not in ds:
                raise KeyError(f"Variable to write not found in dataset: {var_name!r}")
        var_da = ds[str(var_name)]
        var_dims = list(var_da.dims)
        logger.debug("found var_da with name: %s and dims: %s", var_da.name, var_dims)

        alev_id = None
        alevh_id = None
        plev_id = None
        lat_id = None
        lon_id = None
        sdepth_id = None
        lev_id = None
        funcax_id = None
        iceband_id = None

        logger.debug("[CMOR axis debug] var_dims: %s", var_dims)
        has_latlon_dims = "lat" in var_dims and "lon" in var_dims
        has_latitude_dims = "latitude" in var_dims and "longitude" in var_dims
        has_mom6_dims = ("xh" in var_dims or "xq" in var_dims) and (
            "yh" in var_dims or "yq" in var_dims
        )
        if has_latitude_dims and not has_mom6_dims:
            raise ValueError(
                "Found 'latitude'/'longitude' dims without MOM6 grid; expected 'lat'/'lon'."
            )
        i_id = None
        j_id = None
        grid_id = None
        if ("xh" in var_dims or "xq" in var_dims) and (
            "yh" in var_dims or "yq" in var_dims
        ):
            i_id, j_id, var_da, var_dims = self._define_mom6_grid(
                ds, var_name, var_da, var_dims
            )

        elif "nj" in var_dims and "ni" in var_dims:
            grid_id = self._define_cice_grid(ds, var_name, var_da)

        elif ("x1" in var_dims and "y1" in var_dims) or (
            "x0" in var_dims and "y0" in var_dims
        ):
            grid_id = self._define_cism_grid(ds, var_name, var_da)

        # -------------------------
        # --- horizontal axes (use CMOR names) ----
        # -------------------------
        elif has_latlon_dims:
            logger.debug("Defining horizontal axes")
            lat_vals, lat_bnds, _ = _get_1d_with_bounds(ds, "lat", "degrees_north")
            lon_vals, lon_bnds, _ = _get_1d_with_bounds(ds, "lon", "degrees_east")

            logger.debug("Setting lat axis")
            lat_id = cmor.axis(
                table_entry="latitude",
                units="degrees_north",
                coord_vals=lat_vals,
                cell_bounds=lat_bnds,
            )
            logger.debug("Setting lon axis")
            lon_id = cmor.axis(
                table_entry="longitude",
                units="degrees_east",
                coord_vals=lon_vals,
                cell_bounds=lon_bnds,
            )

        elif "lat" in var_dims and "lon" not in var_dims:
            # Zonal mean: latitude-only horizontal axis (no longitude)
            logger.debug("Defining zonal-mean latitude axis (no lon)")
            lat_vals, lat_bnds, _ = _get_1d_with_bounds(ds, "lat", "degrees_north")
            lat_id = cmor.axis(
                table_entry="latitude",
                units="degrees_north",
                coord_vals=lat_vals,
                cell_bounds=lat_bnds,
            )

        # -------------------------
        # ---- time axis ----
        # -------------------------
        time_id = None
        self.load_table(self.tables_root, self.primarytable)
        logger.debug("Define time axis (if present)")
        # Ask the table which time axis this variable needs, before reading the
        # coordinate, so bounds are not gathered for an axis that cannot take them.
        # The CMOR table is keyed by the branded variable name
        # (e.g. 'hur_tpt-100hPa-hxy-u'), not the short CMIP name ('hur'), so the
        # branded name has to be what we look up.
        lookup_name = branded_name or getattr(vdef, "name", "")
        time_entry = self._time_axis_entry(
            self.table_path(self.tables_root, self.primarytable), lookup_name
        )
        tvals, tbnds, t_units = _get_time_and_bounds(
            ds, want_bounds=(time_entry != "time1")
        )

        if tvals is not None and time_entry is not None:
            time_id = cmor.axis(
                table_entry=time_entry,
                units=t_units,
                coord_vals=tvals,
                cell_bounds=tbnds,
            )
            logger.debug(
                "Variable %s: time axis '%s' (bounds %s)",
                lookup_name,
                time_entry,
                "yes" if tbnds is not None else "no",
            )
        elif time_entry is None:
            logger.info(
                "Variable %s has no time axis in table %s (time-independent)",
                lookup_name,
                self.primarytable,
            )

        # -------------------------
        # --- vertical: standard_hybrid_sigma_half
        # -------------------------
        # Checked before the midpoint case: a half-level variable carries
        # 'ilev' rather than 'lev', but the midpoint branch also fires on
        # "lev" in var_dims, and 'ilev' contains 'lev' as a substring only --
        # keeping this first makes the intent explicit rather than relying on
        # that.
        levels = getattr(vdef, "levels", {}) or {}
        if (levels.get("name") or "").lower() in {
            "standard_hybrid_sigma_half",
            "alevhalf",
        }:
            if (self.primarytable or "").lower() not in {
                "atmos",
                "atmoschem",
                "aerosol",
            }:
                raise ValueError(
                    "Hybrid sigma coordinates are only supported for atmospheric tables."
                )
            logger.debug("Defining hybrid sigma half-level axis")
            hyai_name = levels.get("hyai", "hyai")  # A at interfaces
            hybi_name = levels.get("hybi", "hybi")  # B at interfaces
            ps_name = levels.get("ps", "PS")

            # 0) sigma interfaces
            # The coordinate is p = a*p0 + b*ps, so at the reference surface
            # pressure p0 the axis value is a + b.  Using b alone would give a
            # run of zeros at the top, where CAM's levels are pure pressure and
            # hybi is exactly 0.  CAM's own 'ilev' is (a + b) * p0 in hPa,
            # which pipeline.py divides by 1000 for the same reason.
            #
            # 'must_have_bounds: no' in CMIP7_coordinate.json, so the axis
            # takes coordinate values only -- interfaces are points.
            sigma_half = np.asarray(ds[hyai_name].values, dtype="f8") + np.asarray(
                ds[hybi_name].values, dtype="f8"
            )

            # 1) define axis using sigma
            alevh_id = cmor.axis(
                table_entry="standard_hybrid_sigma_half",
                units="1",
                coord_vals=sigma_half,
            )
            cmor.set_cur_dataset_attribute("vertical_label", "alevhalf")

            # 2) z-factors.  The name is the *formula entry* name, not the term
            # name in the output file.  CMIP7_formula_terms.json defines
            # a_half and b_half on dimension 'alevhalf', both with out_name
            # 'a'/'b'.  Passing "a" attaches an entry declared on 'alevel' and
            # CMOR rejects the axis type.  p0 and ps have no vertical
            # dimension, so those are shared with the midpoint case.
            cmor.zfactor(
                zaxis_id=alevh_id,
                zfactor_name="a_half",
                units="",
                axis_ids=[alevh_id],
                zfactor_values=np.asarray(ds[hyai_name].values),
            )
            cmor.zfactor(
                zaxis_id=alevh_id,
                zfactor_name="b_half",
                units="",
                axis_ids=[alevh_id],
                zfactor_values=np.asarray(ds[hybi_name].values),
            )

            cmor.zfactor(
                zaxis_id=alevh_id,
                zfactor_name="p0",
                units="Pa",
                zfactor_values=hybrid_reference_pressure_in_pa(ds),
            )

            # ps(time,lat,lon) zfactor must be DEFINED before the main variable
            ps_values = pressure_values_in_pa(ds[ps_name], ps_name)
            ps_zvar_id = cmor.zfactor(
                zaxis_id=alevh_id,
                zfactor_name="ps",
                units="Pa",
                axis_ids=[
                    time_id,
                    lat_id,
                    lon_id,
                ],  # order must match var’s non-vertical axes
            )

            # stash to write before main variable
            self._pending_ps = (
                ps_zvar_id,
                xr.DataArray(
                    ps_values,
                    dims=ds[ps_name].dims,
                    coords=ds[ps_name].coords,
                    attrs=ds[ps_name].attrs | {"units": "Pa"},
                    name=ps_name,
                ),
            )

        # -------------------------
        # --- vertical: standard_hybrid_sigma
        # -------------------------
        elif (levels.get("name") or "").lower() in {
            "standard_hybrid_sigma",
            "alevel",
            "alev",
        }:
            if (self.primarytable or "").lower() not in {
                "atmos",
                "atmoschem",
                "aerosol",
            }:
                raise ValueError(
                    "Hybrid sigma coordinates are only supported for atmospheric tables."
                )
            # names in the native ds
            logger.debug(" Defining hybrid sigma axis")
            hyam_name = levels.get("hyam", "hyam")  # A mid (dimensionless)
            hybm_name = levels.get("hybm", "hybm")  # B mid (dimensionless)
            hyai_name = levels.get("hyai", "hyai")  # A interfaces (optional)
            hybi_name = levels.get("hybi", "hybi")  # B interfaces (preferred)
            ps_name = levels.get("ps", "PS")

            # 0) sigma mid and bounds (0..1)
            sigma_mid, sigma_bnds = sigma_mid_and_bounds(ds, levels)

            # 1) define axis using sigma
            alev_id = cmor.axis(
                table_entry="standard_hybrid_sigma",
                units="1",
                coord_vals=sigma_mid,
                cell_bounds=sigma_bnds,
            )
            cmor.set_cur_dataset_attribute(
                "vertical_label", "alevel"
            )  # or another valid value

            # 2) z-factors: a(lev), b(lev), p0(scalar), ps(time,lat,lon)
            cmor.zfactor(
                zaxis_id=alev_id,
                zfactor_name="a",
                units="1",
                axis_ids=[alev_id],
                zfactor_values=np.asarray(ds[hyam_name].values),
                zfactor_bounds=np.asarray(ds[hyai_name].values),
            )
            cmor.zfactor(
                zaxis_id=alev_id,
                zfactor_name="b",
                units="1",
                axis_ids=[alev_id],
                zfactor_values=np.asarray(ds[hybm_name].values),
                zfactor_bounds=np.asarray(ds[hybi_name].values),
            )

            cmor.zfactor(
                zaxis_id=alev_id,
                zfactor_name="p0",
                units="Pa",
                zfactor_values=hybrid_reference_pressure_in_pa(ds),
            )

            # ps(time,lat,lon) zfactor must be DEFINED before the main variable
            ps_da = ds[ps_name]  # ensure units are Pa
            ps_values = pressure_values_in_pa(ps_da, ps_name)
            ps_zvar_id = cmor.zfactor(
                zaxis_id=alev_id,
                zfactor_name="ps",
                units="Pa",
                axis_ids=[
                    time_id,
                    lat_id,
                    lon_id,
                ],  # order must match var’s non-vertical axes
            )

            # stash to write before main variable
            self._pending_ps = (
                ps_zvar_id,
                xr.DataArray(
                    ps_values,
                    dims=ps_da.dims,
                    coords=ps_da.coords,
                    attrs=ps_da.attrs | {"units": "Pa"},
                    name=ps_name,
                ),
            )

        # -------------------------
        # --- vertical: pressure
        # -------------------------
        elif "plev" in var_dims:
            # Pressure levels expected in data
            plev = ds["plev"]
            pvals = np.asarray(plev.values, dtype="f8")
            punits = str(plev.attrs.get("units", "")).strip().lower()

            # Optional bounds
            pb = None
            for nm in ("plev_bnds", "plev_bounds"):
                if nm in ds:
                    pb = np.asarray(ds[nm].values, dtype="f8")
                    break

            # --- NEW: normalize to Pa ---
            # Convert hPa/mb/etc → Pa;
            # if units missing but magnitudes look like hPa (<= ~2000), assume hPa
            if punits in {"hpa", "mb", "mbar", "millibar"} or (
                punits == "" and (np.nanmax(pvals) if pvals.size else 0.0) <= 2000.0
            ):
                pvals = pvals * 100.0
                if pb is not None:
                    pb = pb * 100.0
            # (if punits already "pa" or values are already in Pa, do nothing)

            # Debug (optional)
            if pvals.size == 19:
                table_entry = "plev19"
            else:
                table_entry = "plev"

            levels = getattr(vdef, "levels", None) or {}
            name = levels.get("name")
            if isinstance(name, str):
                key = name.strip()
                # Accept entries like plev19, plev7h, plev27, etc.
                if key.lower().startswith("plev"):
                    table_entry = key
            if pb is None:
                pb = bounds_from_centers_1d(pvals, "plev")

            plev_id = cmor.axis(
                table_entry=table_entry,
                units="Pa",
                coord_vals=pvals,
                cell_bounds=pb if pb is not None else None,
            )

        # -------------------------
        # --- vertical: sdepth
        # -------------------------
        elif "sdepth" in var_dims:
            # Read sdepth values from ds as before
            values = ds["sdepth"].values
            logger.debug("Setting sdepth axis")
            # Read depth_bnds from the NetCDF file in the data directory
            depth_bnds_path = (
                Path(__file__).parent.parent.parent / "data" / "depth_bnds.nc"
            )
            if not depth_bnds_path.exists():
                raise FileNotFoundError(
                    f"Expected depth_bnds file not found: {depth_bnds_path}"
                )
            with xr.open_dataset(depth_bnds_path) as ds_bnds:
                depth_bnds = ds_bnds["depth_bnds"].values
            # Ensure depth_bnds matches the length of sdepth
            if depth_bnds.shape[0] > values.shape[0]:
                logger.warning(
                    "Truncating depth_bnds from %d to %d levels to match sdepth",
                    depth_bnds.shape[0],
                    values.shape[0],
                )
                depth_bnds = depth_bnds[: values.shape[0], :]
            sdepth_id = cmor.axis(
                table_entry="sdepth",
                units="m",
                coord_vals=np.asarray(values),
                cell_bounds=depth_bnds,
            )

        # -------------------------
        # --- vertical: z_l
        # -------------------------
        elif "z_l" in var_dims:
            values = ds["z_l"].values
            logger.debug("Setting z_l axis")
            bnds = bounds_from_centers_1d(values, "z_l")
            lev_id = cmor.axis(
                table_entry="depth_coord",
                units="m",
                coord_vals=np.asarray(values),
                cell_bounds=bnds,
            )

        # -------------------------
        # --- vertical: zl
        # -------------------------
        elif "zl" in var_dims:
            ds[var_name] = ds[var_name].rename({"zl": "olevel"})
            var_dims = list(ds[var_name].dims)
            logger.debug(
                "Renaming zl to olevel var_name %s var_dims=%s", var_name, var_dims
            )
            cmor.set_cur_dataset_attribute("vertical_label", "olevel")
            logger.debug("Defining olevel axis")
            values = ds["olevel"].values
            logger.debug("Setting olevel axis")
            zi = ds["zi"].values
            bnds = np.column_stack((zi[:-1], zi[1:]))
            lev_id = cmor.axis(
                table_entry="depth_coord",
                units="m",
                coord_vals=np.asarray(values),
                cell_bounds=bnds,
            )

        # -------------------------
        # --- vertical: zl
        # -------------------------
        elif "zl" in var_dims:
            logger.debug("found zl axis in var_dims for variable %s", var_name)
            ds[var_name] = ds[var_name].rename({"zl": "olevel"})
            var_dims = list(ds[var_name].dims)
            logger.debug(
                "rename zl to olevel var_name %s var_dims=%s", var_name, var_dims
            )
            cmor.set_cur_dataset_attribute("vertical_label", "olevel")
            logger.debug("Defining olevel axis")
            values = ds["olevel"].values
            zl = ds["zl"].values
            bnds = np.column_stack((zl[:-1], zl[1:]))
            lev_id = cmor.axis(
                table_entry="depth_coord",
                units="m",
                coord_vals=np.asarray(values),
                cell_bounds=bnds,
            )
        # -------------------------
        # --- functional dimension: fates_levpft
        # -------------------------
        elif "fates_levpft" in var_dims:
            values = ds["fates_levpft"].values
            logger.debug("Defining functional pft axis for variable %s", var_name)
            logger.debug("fates_levpft values: %s", values)
            logger.debug("Setting functional pft axis")
            funcax_id = cmor.axis(
                table_entry="pft",
                units="",
                coord_vals=np.arange(len(values)),  # np.asarray(values),
            )

        # -------------------------
        # --- functional dimension: fates_levfuel
        # -------------------------
        elif "fates_levfuel" in var_dims:
            values = ds["fates_levfuel"].values
            logger.debug("Defining functional pft axis for variable %s", var_name)
            logger.debug("fates_levfuel values: %s", values)
            logger.debug("Setting functional pft axis")
            funcax_id = cmor.axis(
                table_entry="fuelclass",
                units="",
                coord_vals=np.arange(len(values)),  # np.asarray(values),
            )

        # -------------------------
        # --- ice thickness categories: nc
        # -------------------------
        elif "nc" in var_dims:
            iceband_id = self._define_iceband(ds)

        if "lev" in var_dims and alev_id is None:
            raise ValueError(
                f"Variable '{var_name}' still has a 'lev' dimension but its CMIP "
                "definition does not request a hybrid-sigma axis. Reduce or select "
                "the model level before writing."
            )

        # -------------------------
        # Map dimension names to axis IDs
        # -------------------------
        vegtype_id = None
        if "vegtype" in var_dims:
            if "vegtype" not in ds.coords:
                raise ValueError("vegtype requires vegetation-type coordinate labels")
            vegtype_id = cmor.axis(
                table_entry="vegtype",
                units="",
                coord_vals=ds["vegtype"].values.tolist(),
            )

        landuse_id = None
        if "landuse" in var_dims:
            if "landuse" not in ds.coords:
                raise ValueError("landuse requires land-use coordinate labels")
            landuse_id = cmor.axis(
                table_entry="landuse",
                units="",
                coord_vals=ds["landuse"].values.tolist(),
            )

        soilpools_id = None
        if "soilpools" in var_dims:
            if "soilpools" not in ds.coords:
                raise ValueError("soilpools requires soil-pool coordinate labels")
            soilpools_id = cmor.axis(
                table_entry="soilpools",
                units="",
                coord_vals=ds["soilpools"].values.tolist(),
            )

        dim_to_axis = {
            "time": time_id,
            "alev": alev_id,  # hybrid sigma
            "lev": alev_id,  # sometimes used for hybrid
            "ilev": alevh_id,  # hybrid sigma half levels (interfaces)
            "alevhalf": alevh_id,
            "sdepth": sdepth_id,
            "z_l": lev_id,
            "olevel": lev_id,
            "plev": plev_id,
            "lat": lat_id,
            "latitude": lat_id if lat_id is not None else i_id,
            "lon": lon_id,
            "longitude": lon_id if lon_id is not None else j_id,
            "xh": lon_id,  # MOM6
            "yh": lat_id,  # MOM6
            "xq": lon_id,  # MOM6
            "yq": lat_id,  # MOM6
            "fates_levpft": funcax_id,
            "fates_levfuel": funcax_id,
            "vegtype": vegtype_id,
            "landuse": landuse_id,
            "soilpools": soilpools_id,
            "nc": iceband_id,
        }
        axes_ids = []
        for d in var_dims:
            # For a 2-D native grid, the single cmor.grid() id stands in for both
            # horizontal dimensions: map the y dimension -> grid_id and skip the
            # x dimension.  CICE uses (nj, ni); CISM uses (y1, x1) or (y0, x0).
            if grid_id is not None and d in ("nj", "y1", "y0"):
                axes_ids.append(grid_id)
                continue
            if grid_id is not None and d in ("ni", "x1", "x0"):
                continue
            axis_id = dim_to_axis.get(d)
            logger.debug("[CMOR axis debug] dim '%s' → axis_id: %s", d, axis_id)
            if axis_id is None:
                raise KeyError(
                    f"No axis ID found for dimension '{d}' in variable '{var_name}' {var_dims}"
                )
            axes_ids.append(axis_id)
        self.load_table(self.tables_root, self.primarytable)

        return axes_ids

    @contextmanager
    def _fx_lock(self, name: str):
        """Hold an exclusive lock while one fx variable is checked and written.

        The fx fields are shared by every variable of a run, and written by
        whichever one is processed first.  When variables are CMORized
        concurrently each worker is its own process with its own session, so
        several can find a field absent and write the same file at once.  The
        lock makes that sequence -- look, then write -- atomic between them.

        The lock only holds between processes on the same machine, which is
        where the workers run.  Two jobs on different nodes writing the same
        output directory are not protected.  With no output directory there is
        no file to lock, and the body simply runs.
        """
        if not self._outdir:
            yield
            return
        lock_dir = Path(self._outdir) / ".fx-locks"
        lock_dir.mkdir(parents=True, exist_ok=True)
        with open(lock_dir / f"{name}.lock", "w", encoding="utf-8") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def _fx_on_disk(self, name: str):
        """Return an fx field another run or worker has already written."""
        if not self._outdir:
            return None
        try:
            return open_existing_fx(self._outdir, name)
        except FileNotFoundError:
            return None

    def _write_fx_2d(self, ds: xr.Dataset, name: str, units: str) -> None:
        if name not in ds:
            return

        # Handle curvilinear grid (yh, xh) for deptho
        da = ds[name]
        logger.debug("Setting FX variable %s dims: %s", name, da.dims)
        if set(da.dims) == {"xh", "yh"}:
            self.load_table(self.tables_root, "ocean")
            geo_path = (
                Path(__file__).parent.parent.parent / "data" / "ocean_geometry.nc"
            )
            if not geo_path.exists():
                raise FileNotFoundError(f"Expected geometry file not found: {geo_path}")
            ds_geo = xr.open_dataset(geo_path)
            lat = ds_geo["lath"].values
            lon_raw = np.mod(ds_geo["lonh"].values, 360.0)
            lon_bnds_raw = bounds_from_centers_1d(lon_raw, "lon")
            lon_vals_1d, lon_bnds, shift = roll_for_monotonic_with_bounds(
                lon_raw, lon_bnds_raw
            )
            if lon_bnds.shape[0] > 1:
                # Ensure bounds are strictly increasing and wrap at dateline
                if lon_bnds[0, 0] > 0.0:
                    # Set first lower bound to 0, last upper bound to 360
                    lon_bnds[0, 0] = 0.0
                    lon_bnds[-1, 1] = 360.0
                # Also correct first upper bound to match the first cell
                lon_bnds[0, 1] = lon_bnds[1, 0]
            # Print lon_bnds for a range (debug)
            data = np.roll(da.values, -shift, axis=1)
            # Assign new dims for writing
            data_filled, fillv = filled_for_cmor(
                xr.DataArray(data, dims=["latitude", "longitude"])
            )
            lat_b = bounds_from_centers_1d(lat, "lat")

            lat_id = cmor.axis(
                "latitude", "degrees_north", coord_vals=lat, cell_bounds=lat_b
            )
            logger.debug("FX variable %s define lat_id %s", name, lat_id)
            lon_id = cmor.axis(
                "longitude",
                "degrees_east",
                coord_vals=lon_vals_1d,
                cell_bounds=lon_bnds,
            )
            logger.debug("FX variable %s define lon_id %s", name, lon_id)
            logger.debug("Writing fx variable %s on curvilinear grid", name)
            if name == "deptho":
                name = "deptho_ti-u-hxy-sea"
        else:
            if name in ("areacella_ti-u-hxy-u", "sftlf_ti-u-hxy-u"):
                self.load_table(self.tables_root, "land")
            elif name in ("sftof_ti-u-hxy-u", "deptho", "areacello"):
                self.load_table(self.tables_root, "ocean")
                if name == "deptho":
                    name = "deptho_ti-u-hxy-sea"
            lat = ds["lat"].values
            lon = ds["lon"].values
            lat_b = ds.get("lat_bnds")
            lon_b = ds.get("lon_bnds")
            lat_b = (
                lat_b.values
                if isinstance(lat_b, xr.DataArray)
                else bounds_from_centers_1d(lat, "lat")
            )
            lon_b = (
                lon_b.values
                if isinstance(lon_b, xr.DataArray)
                else bounds_from_centers_1d(lon, "lon")
            )
            lat_id = cmor.axis(
                "latitude", "degrees_north", coord_vals=lat, cell_bounds=lat_b
            )
            lon_id = cmor.axis(
                "longitude", "degrees_east", coord_vals=lon, cell_bounds=lon_b
            )
            data_filled, fillv = filled_for_cmor(da)
        logger.debug("Defining fx variable %s", name)

        var_id = cmor.variable(name, units, [lat_id, lon_id], missing_value=fillv)
        if cmor.has_variable_attribute(var_id, "outputpath"):
            logger.debug(
                "CMOR variable object has outputpath attribute: %s",
                cmor.get_variable_attribute(var_id, "outputpath"),
            )
        logger.debug("Writing FX variable %s id: %s", name, var_id)
        cmor.write(var_id, np.asarray(data_filled))
        cmor.close(var_id)
        logger.debug("Finished writing fx variable %s", name)

    def ensure_fx_written_and_cached(self, ds_regr: xr.Dataset) -> xr.Dataset:
        """
        Ensure <fx variables> exist in ds_regr and are written once as fx.

        If not present in ds_regr, try to read from existing CMOR fx files in outdir.
        If present in ds_regr but not yet written this run, write and cache them.
        Returns ds_regr augmented with any missing fx fields.
        """
        need = [
            ("sftlf_ti-u-hxy-u", "%"),
            ("areacella_ti-u-hxy-u", "m2"),
            ("sftof_ti-u-hxy-u", "%"),
            ("wet", "%"),
            ("areacello_ti-u-hxy-u", "m2"),
            ("mrsofc", "m3 s-1"),
            ("orog", "m"),
            ("thkcello", "m"),
            ("slthick", "m"),
            ("basin", "m2"),
            ("deptho", "m"),
            ("hfgeou", "m"),
            ("masscello", "m3"),
            ("thkcello", "m"),
            ("rootd", "m"),
            ("sftgif", "%"),
            ("sftif", "%"),
        ]  # land fraction, ocean cell area, soil moisture fraction
        out = ds_regr

        # Write sftof_ti-u-hxy-u if present (native grid sea fraction: wet)
        if "sftof_ti-u-hxy-u" in ds_regr and "sftof_ti-u-hxy-u" not in self._fx_written:
            with self._fx_lock("sftof_ti-u-hxy-u"):
                if self._fx_on_disk("sftof_ti-u-hxy-u") is None:
                    logger.debug("Writing fx variable sftof_ti-u-hxy-u")
                    self.load_table(self.tables_root, "ocean")
                    self._write_fx_2d(ds_regr, "sftof_ti-u-hxy-u", "%")
            self._fx_written.add("sftof_ti-u-hxy-u")

        for name, units in need:
            # 1) Already cached this run?
            if name in self._fx_cache:
                if name not in out:
                    out = out.assign({name: self._fx_cache[name]})
                continue

            # 2) Present in regridded dataset? (best case)
            if name in out:
                self._fx_cache[name] = out[name]
                if name not in self._fx_written:
                    # Convert landfrac to % if needed
                    if name == "sftlf_ti-u-hxy-u":
                        v = out[name]
                        if (np.nanmax(v.values) <= 1.0) and v.attrs.get(
                            "units", ""
                        ) not in ("%", "percent"):
                            out = out.assign(
                                {
                                    name: (v * 100.0).assign_attrs(
                                        v.attrs | {"units": "%"}
                                    )
                                }
                            )
                            self._fx_cache[name] = out[name]
                    # Checked again inside the lock: another worker may have
                    # written it between this run deciding to and getting here,
                    # and two CMOR writes of one file race on the same path.
                    with self._fx_lock(name):
                        if self._fx_on_disk(name) is None:
                            self._write_fx_2d(out, name, units)
                    self._fx_written.add(name)
                    continue

            # 3) Not present in ds_regr → try reading existing CMOR fx output
            if self._outdir:
                try:
                    fx_da = open_existing_fx(self._outdir, name)
                except FileNotFoundError:
                    fx_da = None
                if fx_da is not None:
                    # Verify grid match (simple equality on lat/lon values)
                    if (
                        "lat" in out
                        and "lon" in out
                        and np.array_equal(out["lat"].values, fx_da["lat"].values)
                        and np.array_equal(out["lon"].values, fx_da["lon"].values)
                    ):
                        out = out.assign({name: fx_da})
                        self._fx_cache[name] = out[name]
                        self._fx_written.add(name)  # already exists on disk
                        continue
                # If grid mismatch, you could regrid fx_da here; for now, skip.
                # 4) Last resort: leave missing; caller may compute it later
        return out

    # public API
    # -------------------------
    def write_variable(
        self,
        ds: xr.Dataset,
        cmip_var: object,
        vdef: Any,
    ) -> Path:
        """Write one variable from ds to a CMOR-compliant NetCDF file.

        Returns the path CMOR wrote.
        """
        # Pick CMOR table: prefer vdef.table, else vdef.realm (default Amon)
        self.primarytable = (
            getattr(vdef, "table", None) or getattr(vdef, "realm", None) or "atmos"
        )

        logger.debug("Using CMOR table key: %s %s", self.tables_root, self.primarytable)
        self.load_table(self.tables_root, self.primarytable)
        bvn_attr = getattr(cmip_var, "branded_variable_name", None)
        bvn = bvn_attr.name if bvn_attr is not None else None
        if bvn is None:
            # Fall back to vdef.name when no branded variable name is provided
            bvn = getattr(vdef, "name", None)
            if bvn is None:
                raise ValueError(
                    "Cannot determine branded variable name: both "
                    "`cmip_var.branded_variable_name` and `vdef.name` are missing."
                )
        if bvn not in ds:
            logger.warning(
                "Variable '%s' not found in dataset; available variables: %s",
                bvn,
                list(ds.data_vars),
            )
            ds = ds.rename({vdef.name: bvn})
        logger.debug("Preparing to write variable: %s", bvn)  # debug
        data = ds[str(bvn)]

        logger.debug("Ensure fx variables are written and cached")  # debug
        # Without the variable being written: when it is itself an fx field
        # (an fx run), the side path would write it a second time to the same
        # file before the main write below.
        self.ensure_fx_written_and_cached(ds.drop_vars(str(bvn), errors="ignore"))

        units = getattr(vdef, "units", "") or ""
        self.load_table(self.tables_root, self.primarytable)

        # The slabbed write below needs time leading, and _define_axes builds
        # axes_ids in the data's dimension order, so transpose before both.
        if "time" in ds[str(bvn)].dims and ds[str(bvn)].dims[0] != "time":
            logger.info(
                "Transposing %s from %s to put time first for a slabbed write",
                bvn,
                ds[str(bvn)].dims,
            )
            ds = ds.assign({str(bvn): ds[str(bvn)].transpose("time", ...)})
            data = ds[str(bvn)]

        logger.debug("Define CMOR axes for variable %s", bvn)
        axes_ids = self._define_axes(ds, vdef, branded_name=str(bvn))
        logger.debug(
            "[mem] axes defined: dims=%s chunks=%s dtype=%s",
            data.dims,
            getattr(data, "chunks", None),
            data.dtype,
        )
        logger.debug("Prepare data for CMOR %s", data.dtype)
        data_filled, fillv = filled_for_cmor(data)
        logger.debug(
            "[mem] after filled_for_cmor: dims=%s chunks=%s dtype=%s",
            data_filled.dims,
            getattr(data_filled, "chunks", None),
            data_filled.dtype,
        )
        if "zl" in data_filled.dims:
            data_filled = data_filled.rename({"zl": "olevel"})
        elif "zi" in data_filled.dims:
            data_filled = data_filled.rename({"zi": "olevel"})
        self.load_table(self.tables_root, self.primarytable)

        var_entry = getattr(cmip_var, "branded_variable_name", bvn)
        if hasattr(var_entry, "name"):
            var_entry = var_entry.name
        elif hasattr(var_entry, "value"):
            var_entry = var_entry.value
        else:
            var_entry = str(var_entry)

        logger.debug("Define CMOR variable %s", var_entry)
        var_id = cmor.variable(
            var_entry,
            units,
            axes_ids,
            # A hand-set value from data/<model>_positive.yaml wins; otherwise
            # take the table's, which is what CMOR checks against anyway.
            positive=(
                getattr(vdef, "positive", None)
                or self._positive_entry(
                    self.table_path(self.tables_root, self.primarytable), str(bvn)
                )
            ),
            missing_value=fillv,
        )
        logger.debug("Now define time dimension and write data")
        # if "lat" in data.dims and "lon" in data.dims:
        #     # These should be pulled fromt he grid in the tables
        #     cmor.set_cur_dataset_attribute("grid", "1x1 degree")
        #     cmor.set_cur_dataset_attribute("grid_label", vdef.get("grid_label", "gr"))
        # else:
        #     # These should be pulled fromt he grid in the tables
        #     cmor.set_cur_dataset_attribute("grid", "curvilinear")
        #     cmor.set_cur_dataset_attribute("grid_label", vdef.get("grid_label", "gn"))
        # ---- Prepare time info for this write (local, not cached) ----
        time_da = ds.coords.get("time")
        if time_da is None:
            time_da = ds.get("time")
        nt = 0

        # ---- Main variable write ----
        # Write in time slabs so a large field is never fully materialized in
        # memory at once.  np.asarray(data_filled) pulls the ENTIRE regridded
        # variable into RAM; for high-frequency 3-D output that is tens to
        # hundreds of GB and OOMs the process (monthly 3-D and high-frequency
        # 2-D are small enough to fit, which is why only high-frequency 3-D
        # crashes).  CMOR appends across successive writes via 'ntimes_passed',
        # so slabbing bounds peak memory to a single slab.  Only applied when
        # 'time' is the leading axis (matching the CMOR axis order); otherwise
        # fall back to the original single write.
        logger.debug(
            "[mem] cmor.variable done, about to write: dims=%s chunks=%s",
            data_filled.dims,
            getattr(data_filled, "chunks", None),
        )
        logger.debug("Writing CMOR variable %s", var_id)  # debug
        if data_filled.dims and data_filled.dims[0] == "time":
            ntime = int(data_filled.sizes["time"])
            # bytes for one time record (product of the non-time dim sizes)
            rec_bytes = data_filled.dtype.itemsize
            for d in data_filled.dims:
                if d != "time":
                    rec_bytes *= int(data_filled.sizes[d])
            # Follow the array's own chunking.  Sizing from output bytes is
            # misleading: producing one small output record pulls the much
            # larger native field behind it.
            time_chunks = None
            chunks = getattr(data_filled, "chunks", None)
            if chunks:
                time_chunks = chunks[0]
            if time_chunks:
                slab = max(1, min(ntime, max(time_chunks)))
            else:
                # not dask-backed: fall back to a byte target on the output
                slab = max(1, min(ntime, int((512 * 1024 * 1024) // max(rec_bytes, 1))))
            logger.debug(
                "Slabbed CMOR write: ntime=%d, slab=%d (%.1f MB/record)",
                ntime,
                slab,
                rec_bytes / (1024 * 1024),
            )
            # Progress is reported about ten times over rather than once per
            # slab, since fifty years of daily data runs to some 1500 slabs.
            # The first and last are always reported, so the slab size and the
            # finish are never missing.
            slabs = max(1, -(-ntime // slab))
            report_every = max(1, slabs // 10)
            for index, start in enumerate(range(0, ntime, slab)):
                stop = min(start + slab, ntime)
                tell = index == 0 or index == slabs - 1 or index % report_every == 0
                block = np.asarray(data_filled.isel(time=slice(start, stop)))
                if tell:
                    logger.debug(
                        "[mem] slab %d of %d (%d:%d of %d), %.1f MB; writing",
                        index + 1,
                        slabs,
                        start,
                        stop,
                        ntime,
                        block.nbytes / (1024 * 1024),
                    )
                cmor.write(var_id, block, ntimes_passed=stop - start)
        else:
            cmor.write(
                var_id,
                np.asarray(data_filled),
                ntimes_passed=nt,
            )
        logger.debug("Finished writing CMOR variable %s", var_id)  # debug

        # ---- Hybrid ps streaming (if present) ----
        if self._pending_ps is not None:
            ps_id, ps_da = self._pending_ps
            if "time" in ps_da.dims:
                ps_da = ps_da.transpose("time", "lat", "lon")
                nt_ps = int(ps_da.sizes["time"])
            else:
                nt_ps = 0
            ps_filled, _ = filled_for_cmor(ps_da)
            if nt_ps > 0:
                cmor.write(
                    ps_id,
                    np.asarray(ps_filled),
                    ntimes_passed=nt_ps,
                    store_with=var_id,
                )
            else:
                cmor.write(ps_id, np.asarray(ps_filled), store_with=var_id)
            self._pending_ps = None

        # file_name=True makes close return the name of the file it just
        # wrote, which it always does when given a variable id.
        written_path = cmor.close(var_id, file_name=True)
        if not written_path:
            raise RuntimeError(f"CMOR closed {bvn} without naming the file it wrote")
        path = Path(written_path)
        with netCDF4.Dataset(path, mode="a") as output:
            for name in _LEGACY_GLOBAL_ATTRIBUTES:
                if name in output.ncattrs():
                    output.delncattr(name)
        normalize_written_cf_metadata(
            path,
            variable_id=str(getattr(vdef, "name", bvn)),
            table_path=self.table_path(self.tables_root, self.primarytable),
            branded_name=str(bvn),
        )
        return path
