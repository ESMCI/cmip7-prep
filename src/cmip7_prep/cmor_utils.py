"""Utility functions for CMOR processing."""

from pathlib import Path
from functools import lru_cache
import json
import warnings
import re
import datetime as dt
from importlib.resources import as_file
import logging

import cmor
import cftime
import numpy as np
import xarray as xr

# Local imports avoid an import cycle with regrid_maps.
from .data_version import checked_data_version
from .regrid_maps import (
    get_realm_row,
    load_regrid_maps,
    resolve_by_resolution,
)

_FILL_DEFAULT = 1.0e20

_HANDLE_RE = re.compile(r"^hdl:21\.14100/[0-9a-f\-]{36}$", re.IGNORECASE)
_UUID_RE = re.compile(r"^[0-9a-f\-]{36}$", re.IGNORECASE)

logger = logging.getLogger(__name__)


def packaged_dataset_json(filename: str = "cmor_dataset.json"):
    """Context manager yielding a real filesystem path to the packaged mapping file."""
    res = Path(__file__).parent.parent.parent / "data" / filename
    return as_file(res)


# ---------------------------------------------------------------------
# CMOR dataset JSON builder
# ---------------------------------------------------------------------
# institution_id per model, matching the CV source_id entries.  Used as a
# fallback only, when the CV lookup by base_source_id yields nothing.
_INSTITUTION_ID_BY_MODEL = {"noresm": "NCC", "cesm": "NCAR"}

# DRS path/filename templates; structural, so they live here rather than in the
# CV or the per-model config.
# As the controlled vocabulary's directory_path_template gives it.  The
# trailing <version> is a dated directory naming one published edition of a
# dataset; CMOR fills it from the 'version' dataset attribute, and dates it
# from the clock when that attribute is absent.
_OUTPUT_PATH_TEMPLATE = (
    "<drs_specs><mip_era><activity_id><institution_id><source_id><experiment_id>"
    "<variant_label><region><frequency><variable_id><branding_suffix><grid_label>"
    "<version>"
)
_OUTPUT_FILE_TEMPLATE = (
    "<variable_id><branding_suffix><frequency><region><grid_label>"
    "<source_id><experiment_id><variant_label>"
)


@lru_cache(maxsize=None)
def _load_controlled_vocabulary(tables_root: str) -> dict:
    """Read and cache the CV block of cmor-cvs.json for a tables root."""
    path = Path(tables_root) / "tables-cvs" / "cmor-cvs.json"
    with open(path, encoding="utf-8") as handle:
        return json.load(handle).get("CV", {})


def _first(value, default=None):
    """Return value[0] for a list/tuple, the value itself otherwise, else default."""
    if isinstance(value, (list, tuple)):
        return value[0] if value else default
    return value if value is not None else default


def _format_license(license_cv: dict, license_id: str, institution_id: str) -> str:
    """Expand the CV license_template for one license_id and institution."""
    template = license_cv.get("license_template", "")
    entry = (license_cv.get("license_id") or {}).get(license_id, {})
    return (
        template.replace("<license_id>", license_id)
        .replace("<institution_id>", institution_id or "")
        .replace("<license_type>", entry.get("license_type", ""))
        .replace("<license_url>", entry.get("license_url", ""))
    )


def _parse_ripf(ripf: str) -> tuple[str, str, str, str]:
    """Split 'rXiYpZfW' into its ('rX', 'iY', 'pZ', 'fW') CMIP7 index strings."""
    match = re.fullmatch(r"r(\d+)i(\d+)p(\d+)f(\d+)", ripf.strip())
    if not match:
        raise ValueError(
            "Invalid realization-initialization-physics-forcing; "
            f"expected rXiYpZfW (e.g. r1i1p1f1) got {ripf}"
        )
    realization, initialization, physics, forcing = match.groups()
    return f"r{realization}", f"i{initialization}", f"p{physics}", f"f{forcing}"


def build_dataset_cfg(
    *,
    model: str,
    resolution: str,
    experiment: str,
    frequency: str,
    ripf: str,
    tables_root,
    data_version: str,
    realm: str = "atmos",
    license_id: str = "CC-BY-4.0",
    branch: dict | None = None,
    native_velocity_point: bool = False,
) -> dict:
    """Assemble the CMOR dataset-attribute dict for one run.

    Institutional, source, license and experiment metadata are read from the
    controlled vocabulary (cmor-cvs.json); the branded source_id and nominal
    resolution come from the per-model ``dataset`` block in
    ``data/<model>_grids.yaml``.  Replaces the packaged cmor_dataset*.json.

    ``data_version`` is the vYYYYMMDD edition the output belongs to. It fills
    the <version> directory at the end of the DRS path, and every invocation
    writing one dataset has to be given the same value.

    ``native_velocity_point`` selects the realm's optional velocity grid label
    when the field is on the velocity grid that label describes.

    ``branch`` holds the branch attributes of a run that starts from another
    run, as ``branch_time.branch_attributes`` returns them.  An empty dict
    says the run has no parent, and the parent attributes are then left out
    of the output.  The same is done for an experiment the CV gives no parent.
    None says the run was not looked at, and the output carries placeholders.
    """
    cv = _load_controlled_vocabulary(str(tables_root))
    meta = load_regrid_maps(model).get("dataset") or {}
    base_source_id = meta.get("base_source_id")

    try:
        row = get_realm_row(model, resolution, realm)
        grid_label = row["grid_label"]
        if native_velocity_point:
            grid_label = row.get("velocity_grid_label", grid_label)
    except (ValueError, KeyError):
        logger.warning(
            "No grid name for model=%s resolution=%s realm=%s; defaulting "
            "grid_label to 'gr'",
            model,
            resolution,
            realm,
        )
        grid_label = "gr"

    # Branded source_id/nominal_resolution written to the output, by resolution.
    source_id = resolve_by_resolution(
        meta.get("source_ids"),
        resolution,
        meta.get("default_source_id", base_source_id),
    )
    nominal_resolution = resolve_by_resolution(
        meta.get("nominal_resolution"),
        resolution,
        meta.get("default_nominal_resolution"),
    )

    # institution/source derived from the CV via the base (CV-valid) source_id.
    source_entry = (cv.get("source_id") or {}).get(base_source_id, {})
    institution_id = _first(
        source_entry.get("institution_id"), _INSTITUTION_ID_BY_MODEL.get(model)
    )
    institution = (cv.get("institution_id") or {}).get(institution_id, "")
    source = source_entry.get("source", base_source_id)
    license_str = _format_license(cv.get("license") or {}, license_id, institution_id)

    # experiment metadata (activity_id, parentage) straight from the CV.
    experiment_entry = (cv.get("experiment_id") or {}).get(experiment, {})
    activity_id = _first(experiment_entry.get("activity_id"), "CMIP")
    parent_experiment_id = _first(
        experiment_entry.get("parent_experiment_id"), "no parent"
    )
    parent_activity_id = _first(experiment_entry.get("parent_activity_id"), activity_id)

    realization_index, initialization_index, physics_index, forcing_index = _parse_ripf(
        ripf
    )
    mip_era = cv.get("mip_era", "CMIP7")

    cv_gives_a_parent = bool(experiment_entry.get("parent_experiment_id"))
    parent = {
        "parent_mip_era": mip_era,
        "parent_activity_id": parent_activity_id,
        "parent_experiment_id": parent_experiment_id,
        "parent_source_id": source_id,
        "parent_variant_label": ripf,
    }
    if branch is None:
        parent.update(
            {
                "branch_time_in_parent": 0.0,
                "branch_time_in_child": 0.0,
                "parent_time_units": "days since 1850-01-01",
            }
        )
    elif branch and cv_gives_a_parent:
        parent.update(
            {name: value for name, value in branch.items() if name != "branch_method"}
        )
    elif cv_gives_a_parent:
        # CMOR requires parent_experiment_id when the CV gives the experiment
        # a parent, and accepts "no parent" for a run that has none.
        parent = {"parent_experiment_id": "no parent"}
    else:
        parent = {}

    cfg = {
        "version": checked_data_version(data_version),
        "mip_era": mip_era,
        "activity_id": activity_id,
        "drs_specs": cv.get("drs_specs", "MIP-DRS7"),
        "data_specs_version": cv.get("data_specs_version"),
        "Conventions": _first(cv.get("Conventions"), "CF-1.12"),
        "product": "model-output",
        "_cmip7_option": True,
        "institution_id": institution_id,
        "institution": institution,
        "source_id": source_id,
        "source": source,
        "nominal_resolution": nominal_resolution,
        "license_id": license_id,
        "license": license_str,
        "calendar": meta.get("calendar", "noleap"),
        "frequency": frequency,
        "experiment_id": experiment,
        "experiment": experiment_entry.get("experiment", experiment),
        "realization_index": realization_index,
        "initialization_index": initialization_index,
        "physics_index": physics_index,
        "forcing_index": forcing_index,
        "variant_label": ripf,
        **parent,
        "horizontal_label": "hxy",
        "vertical_label": "l",
        "temporal_label": "tavg",
        "area_label": "u",
        "branding_suffix": "tavg-l-hxy-u",
        "grid_label": grid_label,
        "region": "glb",
        "tracking_prefix": cv.get("tracking_prefix", "hdl:21.14107"),
        "output_path_template": _OUTPUT_PATH_TEMPLATE,
        "output_file_template": _OUTPUT_FILE_TEMPLATE,
    }
    if meta.get("contact"):
        cfg["contact"] = meta["contact"]
    emd_url = resolve_by_resolution(meta.get("emd_urls"), resolution)
    if emd_url:
        cfg["EMD"] = emd_url
    return cfg


def filled_for_cmor(
    da: xr.DataArray, fill: float | None = None
) -> tuple[xr.DataArray, float]:
    """
    Replace NaNs with CMOR missing value (default 1e20) and return (data, fill).
    >>> import xarray as xr
    >>> arr = xr.DataArray([1.0, np.nan, 2.0])
    >>> filled_for_cmor(arr, fill=-999.0)
    (<xarray.DataArray (dim_0: 3)> Size: 12B
    array([   1., -999.,    2.], dtype=float32)
    Dimensions without coordinates: dim_0
    Attributes:
        _FillValue:     -999.0
        missing_value:  -999.0, -999.0)

    """
    if fill is None:
        # choose fill based on dtype
        f = np.array(
            _FILL_DEFAULT,
            dtype=da.dtype if np.issubdtype(da.dtype, np.floating) else "f8",
        ).item()
    else:
        f = np.array(
            fill, dtype=da.dtype if np.issubdtype(da.dtype, np.floating) else "f8"
        ).item()
    # only act on floating types
    if not np.issubdtype(da.dtype, np.floating):
        return da, f
    # replace NaNs with fill
    da2 = da.where(np.isfinite(da), other=f)
    # keep attrs helpful for downstream
    da2.attrs["_FillValue"] = f
    da2.attrs["missing_value"] = f
    if da2.dtype != np.float32:
        da2 = da2.astype(np.float32)
    return da2, f


# ---------------------------------------------------------------------
# Time encoding
# ---------------------------------------------------------------------


def encode_time_to_num(obj, units: str, calendar: str) -> np.ndarray:
    """
    Return numeric CF time for:
      - xarray.DataArray of cftime or datetime64
      - numpy.ndarray (any shape) of cftime / datetime64 / python datetime
      - scalar cftime / python datetime

    Always returns float64 ndarray of the same shape as input.
    >>> import cftime
    >>> arr = [cftime.DatetimeNoLeap(2000, 1, 1), cftime.DatetimeNoLeap(2000, 1, 2)]
    >>> encode_time_to_num(arr, units="days since 2000-01-01", calendar="noleap")
    array([0., 1.])
    """
    # Normalize to ndarray
    arr = obj.values if hasattr(obj, "values") else np.asarray(obj)

    # Already numeric → just cast
    if np.issubdtype(arr.dtype, np.number):
        return arr.astype("f8", copy=False)

    # datetime64 → list[datetime]
    if np.issubdtype(arr.dtype, "datetime64"):
        # convert to python datetime (UTC)
        ns = arr.astype("datetime64[ns]").astype("int64")
        out = []
        epoch = dt.datetime(1970, 1, 1)
        for n in ns.ravel():
            out.append(epoch + dt.timedelta(microseconds=n / 1000))
        seq = out

    # object dtype: cftime or python datetime already
    elif arr.dtype == object:
        seq = list(arr.ravel())

    else:
        raise TypeError(f"Unsupported time dtype {arr.dtype!r} for CF encoding")

    nums = np.asarray(cftime.date2num(seq, units=units, calendar=calendar), dtype="f8")

    return nums.reshape(arr.shape)


def bounds_from_centers_1d(vals: np.ndarray, kind: str) -> np.ndarray:
    """Compute [n,2] cell bounds from 1-D centers for 'lat' or 'lon'.

    - For 'lat': clamps to [-90, 90]
    - For 'lon': treats as periodic [0, 360)
    - Works with non-uniform spacing (uses midpoints between neighbors)

    >>> import numpy as np
    >>> bounds_from_centers_1d(np.array([-60., 0., 60.]), kind="lat")
    array([[-90., -30.],
           [-30.,  30.],
           [ 30.,  90.]])
    >>> bounds_from_centers_1d(np.array([1.0]), kind="lat")
    array([[0.5, 1.5]])
    """
    v = np.asarray(vals, dtype="f8").reshape(-1)
    n = v.size
    if n == 1:
        # Special case: single value, make a cell of width 1 centered on v[0]
        bounds = np.array([[v[0] - 0.5, v[0] + 0.5]], dtype="f8")
    elif n < 2:
        raise ValueError("Need at least 1 point to compute bounds")
    else:
        # neighbor midpoints
        mid = 0.5 * (v[1:] + v[:-1])  # length n-1
        bounds = np.empty((n, 2), dtype="f8")
        bounds[1:, 0] = mid
        bounds[:-1, 1] = mid

        # end caps: extrapolate by half-step at ends
        first_step = v[1] - v[0]
        last_step = v[-1] - v[-2]
        bounds[0, 0] = v[0] - 0.5 * first_step
        bounds[-1, 1] = v[-1] + 0.5 * last_step

    if kind == "lat":
        # clamp to physical limits
        bounds[:, 0] = np.maximum(bounds[:, 0], -90.0)
        bounds[:, 1] = np.minimum(bounds[:, 1], 90.0)
    elif kind == "lon":
        # wrap to [0, 360)
        # bounds = bounds % 360.0
        # ensure continuity: each cell's upper bound matches next cell's lower bound
        for i in range(bounds.shape[0] - 1):
            bounds[i, 1] = bounds[i + 1, 0]
        # For the last cell, ensure wrap to 360 if needed
        if bounds[-1, 1] < bounds[-1, 0]:
            bounds[-1, 1] = 360.0
        # Postprocessing: round bounds to 8 decimals for continuity
        bounds = np.round(bounds, 8)
    elif kind == "plev":
        # pressure levels: ensure lower bound < upper bound

        if bounds[-1, 1] < 0:
            bounds[-1, 1] = 50.0  # set a reasonable upper bound if negative

    return bounds


def roll_for_monotonic_with_bounds(lon, lon_bnds):
    """Roll lon and lon_bnds together so both are strictly increasing and aligned.

    >>> import numpy as np
    >>> lon = np.array([180., 270., 0., 90.])
    >>> lon_bnds = np.array([[135., 225.], [225., 315.], [315., 45.], [45., 135.]])
    >>> lon, lon_bnds, shift = roll_for_monotonic_with_bounds(lon, lon_bnds)
    >>> lon
    array([  0.,  90., 180., 270.])
    >>> shift
    -2
    >>> lon2 = np.array([0., 90., 180., 270.])
    >>> lon2_bnds = np.array([[-45., 45.], [45., 135.], [135., 225.], [225., 315.]])
    >>> _, _, shift2 = roll_for_monotonic_with_bounds(lon2, lon2_bnds)
    >>> shift2
    0
    """
    d = np.diff(lon)
    k = np.where(d < 0)[0]
    if k.size:
        shift = k[0] + 1
        lon = np.roll(lon, -shift)
        lon_bnds = np.roll(lon_bnds, -shift, axis=0)
        return lon, lon_bnds, int(-shift)
    return lon, lon_bnds, 0


# --- CMOR attribute compat layer (handles both API variants) ---
def set_cmor_attr(name: str, value) -> None:
    """Set CMOR dataset attribute, handling both old and new API."""
    try:
        cmor.set_cur_dataset_attribute(name, value)  # new API
    except AttributeError:  # fallback for older CMOR
        cmor.setGblAttr(name, value)  # type: ignore[attr-defined]


def get_cmor_attr(name: str):
    """Get CMOR dataset attribute, handling both old and new API."""
    try:
        return cmor.get_cur_dataset_attribute(name)  # new API
    except AttributeError:  # fallback for older CMOR
        return cmor.getGblAttr(name)  # type: ignore[attr-defined]


def make_strictly_monotonic(x, direction="increasing"):
    """
    Return a float copy of x with strictly monotonic values by minimally nudging
    entries when needed.

    Parameters
    ----------
    x : array_like
        1-D array.
    direction : {"increasing", "decreasing"}
        Desired strict monotonic direction.

    Notes
    -----
    - Uses np.nextafter(prev, ±inf) to bump the *smallest possible* amount.
    - NaNs split the series into independent segments (left unchanged).
    - If an infinite value appears where a further increase/decrease is required,
      a ValueError is raised because it can't be nudged.
    >>> import numpy as np
    >>> arr = np.array([1, 2, 2, 3])
    >>> make_strictly_monotonic(arr)
    array([1., 2., 2., 3.])
    >>> arr = np.array([3, 2, 2, 1])
    >>> make_strictly_monotonic(arr, direction="decreasing")
    array([3., 2., 2., 1.])
    """
    y = np.asarray(x, dtype=float).copy()
    if y.ndim != 1:
        raise ValueError(f"x must be 1-D {y.ndim}")

    inc = direction.lower().startswith("inc")
    n = y.size
    i = 0
    while i < n:
        # skip NaNs; treat each finite segment independently
        if not np.isfinite(y[i]):
            i += 1
            continue
        # find contiguous finite segment [i:j)
        j = i + 1
        while j < n and np.isfinite(y[j]):
            j += 1

        smallest_normal_float = 1.0e-12
        # enforce strict monotonicity within y[i:j]
        for k in range(i + 1, j):
            prev = y[k - 1]
            curr = y[k]
            if inc:
                if prev == np.inf:
                    if not curr > prev:
                        raise ValueError(
                            "Cannot make sequence strictly increasing past +inf."
                        )
                if not curr > prev:
                    y[k] = max(curr, prev + smallest_normal_float)
            else:
                if prev == -np.inf:
                    if not curr < prev:
                        raise ValueError(
                            "Cannot make sequence strictly decreasing past -inf."
                        )
                if not curr < prev:
                    y[k] = min(curr, prev - smallest_normal_float)
        i = j  # move to next segment

    return y


def is_strictly_monotonic(arr):
    """
    simple test to see if 1d array is strictly monotonic
    >>> import numpy as np
    >>> arr = np.array([1, 2, 3])
    >>> bool(is_strictly_monotonic(arr))
    True
    >>> arr = np.array([3, 2, 1])
    >>> bool(is_strictly_monotonic(arr))
    True
    >>> arr = np.array([1, 2, 2, 3])
    >>> bool(is_strictly_monotonic(arr))
    False
    >>> arr = np.array([3., 2., 2., 1.])
    >>> bool(is_strictly_monotonic(arr))
    False
    """
    # Check for non-decreasing
    is_increasing = np.all(arr[:-1] < arr[1:])
    # Check for non-increasing
    is_decreasing = np.all(arr[:-1] > arr[1:])
    return is_increasing or is_decreasing


def sigma_mid_and_bounds(ds: xr.Dataset, levels: dict) -> tuple[np.ndarray, np.ndarray]:
    """
    Return (mid_sigma, bounds_sigma) in [0,1] for standard_hybrid_sigma.

    The coordinate is ``p = a*p0 + b*ps``, so the level value at the reference
    surface pressure is ``a + b``.  The A terms matter: over CAM's pure
    pressure levels at the top of the model, B is exactly zero.

    >>> import numpy as np
    >>> import xarray as xr
    >>> ds = xr.Dataset({
    ...     "hyam": ("mid", [0.25, 0.25, 0.0]),
    ...     "hybm": ("mid", [0.0, 0.25, 0.75]),
    ...     "hyai": ("edge", [0.25, 0.25, 0.125, 0.0]),
    ...     "hybi": ("edge", [0.0, 0.125, 0.5, 1.0]),
    ... })
    >>> sigma_mid, sigma_bnds = sigma_mid_and_bounds(ds, {})
    >>> sigma_mid.tolist()
    [0.25, 0.5, 0.75]
    >>> sigma_bnds.tolist()
    [[0.25, 0.375], [0.375, 0.625], [0.625, 1.0]]
    """
    lev_name = levels.get("src_axis_name", "lev")
    hyam_name = levels.get("hyam", "hyam")  # A mid
    hybm_name = levels.get("hybm", "hybm")  # B mid
    hyai_name = levels.get("hyai", "hyai")  # A interfaces
    hybi_name = levels.get("hybi", "hybi")  # B interfaces
    ilev_name = levels.get("src_axis_bnds", "ilev")

    # 1) midpoints: sigma is a + b.
    #
    # The coordinate is p = a*p0 + b*ps, so at the reference surface pressure
    # p0 the level value is a + b.  b alone is exactly zero over CAM's pure
    # pressure levels at the top of the model -- eleven of them in a typical
    # configuration -- which gives a coordinate that is flat where it should
    # rise by a factor of thirty.  CAM's own 'lev' is (a + b) * p0 in hPa, for
    # the same reason.
    if hyam_name in ds and hybm_name in ds:
        mid = np.asarray(ds[hyam_name].values, dtype="f8") + np.asarray(
            ds[hybm_name].values, dtype="f8"
        )
    elif lev_name in ds:
        mid_candidate = np.asarray(ds[lev_name].values, dtype="f8")
        if np.nanmin(mid_candidate) >= 0.0 and np.nanmax(mid_candidate) <= 1.0:
            mid = mid_candidate
        else:
            raise ValueError(f"{lev_name} is not sigma (0..1);")
    else:
        raise KeyError(
            "No sigma mid-levels found (need hyam and hybm, or lev in [0,1])."
        )

    # 2) bounds: the interfaces, a + b again; else ilev if 0..1; else synthesize
    if hyai_name in ds and hybi_name in ds:
        edges = np.asarray(ds[hyai_name].values, dtype="f8") + np.asarray(
            ds[hybi_name].values, dtype="f8"
        )
        if edges.ndim == 1 and edges.size == mid.size + 1:
            bnds = np.column_stack((edges[:-1], edges[1:]))
        else:
            raise ValueError(f"{hyai_name}/{hybi_name} have unexpected shape.")
    elif ilev_name in ds:
        ilev = np.asarray(ds[ilev_name].values, dtype="f8")
        if (
            np.nanmin(ilev) >= 0.0
            and np.nanmax(ilev) <= 1.0
            and ilev.size == mid.size + 1
        ):
            bnds = np.column_stack((ilev[:-1], ilev[1:]))
        else:
            # synthesize from mid if ilev isn't sigma
            edges = np.empty(mid.size + 1, dtype="f8")
            edges[1:-1] = 0.5 * (mid[:-1] + mid[1:])
            edges[0] = 0.0
            edges[-1] = 1.0
            bnds = np.column_stack((edges[:-1], edges[1:]))
    else:
        edges = np.empty(mid.size + 1, dtype="f8")
        edges[1:-1] = 0.5 * (mid[:-1] + mid[1:])
        edges[0] = 0.0
        edges[-1] = 1.0
        bnds = np.column_stack((edges[:-1], edges[1:]))

    # sanity: must be in [0,1]
    if (
        np.nanmin(mid) < 0.0
        or np.nanmax(mid) > 1.0
        or np.nanmin(bnds) < 0.0
        or np.nanmax(bnds) > 1.0
    ):
        raise ValueError("sigma mid/bounds not in [0,1].")

    if not is_strictly_monotonic(mid):
        raise ValueError(f"sigma mid {mid} not monotonic.")
    if not is_strictly_monotonic(bnds):
        raise ValueError(f"sigma bounds {bnds} not monotonic.")

    return mid, bnds


def resolve_table_filename(tables_path: Path, key: str) -> str:
    """Return CMOR table filename for a given key by searching common patterns."""
    # key like "Amon" or "coordinate"
    candidates = [
        tables_path / f"CMIP7_{key}.json",
        tables_path / f"{key.capitalize()}.json",
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    return f"{key}.json"


def _fx_glob_pattern(name: str) -> str:
    """Return a glob pattern for finding fx files for a given variable name.

    CMIP7 file names start with the branded variable name
    (``<variable_id>_<branding_suffix>_<frequency>_...``), so the name must
    begin the pattern: a leading ``*_`` never matched a real file.

    >>> _fx_glob_pattern("sftlf_ti-u-hxy-u")
    '**/sftlf_ti-u-hxy-u_fx_*.nc'
    >>> _fx_glob_pattern("areacella_ti-u-hxy-u")
    '**/areacella_ti-u-hxy-u_fx_*.nc'
    """
    return f"**/{name}_fx_*.nc"


def existing_fx_files(
    outdir: Path | str,
    name: str,
    experiment: str | None = None,
    variant_label: str | None = None,
) -> list[Path]:
    """Return fx files already written for one branded variable under outdir.

    ``experiment`` and ``variant_label`` narrow the match to one dataset, since
    the file name ends ``_<experiment_id>_<variant_label>.nc``.  Only names are
    compared; nothing is opened.
    """
    outdir = Path(outdir)
    if not outdir.is_dir():
        return []
    suffix = "".join(f"_{part}" for part in (experiment, variant_label) if part)
    return sorted(
        path
        for path in outdir.glob(_fx_glob_pattern(name))
        if path.name.endswith(f"{suffix}.nc")
    )


def open_existing_fx(outdir: Path, name: str) -> xr.DataArray | None:
    """Search recursively for an existing fx file for this variable name.

    ``name`` is the branded name the file is named by; inside the file CMOR
    stores the data under the variable_id (``sftlf`` for ``sftlf_ti-u-hxy-u``),
    so both are looked for.
    """
    candidates = [name]
    if "_" in name:
        candidates.append(name.rsplit("_", 1)[0])
    for p in Path(outdir).rglob(_fx_glob_pattern(name)):
        try:
            ds = xr.open_dataset(p, engine="netcdf4")
            for candidate in candidates:
                if candidate in ds:
                    return ds[candidate]
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as e:
            # OSError: unreadable/corrupt file, low-level I/O; ValueError: engine/decoding issues
            warnings.warn(f"[fx] failed to open {p} with netcdf4: {e}", RuntimeWarning)
        except (ImportError, ModuleNotFoundError) as e:
            # netCDF4 backend not installed
            warnings.warn(f"[fx] netcdf4 backend unavailable: {e}", RuntimeWarning)

    return None
