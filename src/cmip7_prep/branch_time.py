"""Branch attributes for a run that starts from another run.

A CMORized file names the date in the parent run that its own run started
from.  CIME records the parent and that date in the case's env_run.xml, as
RUN_REFCASE and RUN_REFDATE.  The attributes give the date as a number in the
time units of the parent's files, so those units are read from one of the
parent's history files.

Components need not share time units, so the attributes are worked out for the
component of the realm being written.

A run may be made in several cases, each started from the end of the one
before.  The parent of such a run is the parent of its first case, so the
attributes of every one of its cases come from the first case.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from xml.etree import ElementTree

import cftime
import xarray as xr

from .reference_run import REALM_COMPONENT, env_run_path

logger = logging.getLogger(__name__)

# How many files are opened in the search for one with a time axis.
MAX_FILES_TRIED = 20

# The run types that start from another case.
STARTS_FROM_A_CASE = ("hybrid", "branch")


def read_env_run(case_dir: os.PathLike | str) -> dict[str, str]:
    """Return the value of every entry in a case's env_run.xml, by its id."""
    path = env_run_path(case_dir)
    if not path.is_file():
        raise FileNotFoundError(f"No env_run.xml at {path}")
    root = ElementTree.parse(path).getroot()
    return {
        entry.get("id"): entry.get("value", "")
        for entry in root.iter("entry")
        if entry.get("id")
    }


def time_units_and_calendar(directory: os.PathLike | str) -> tuple[str, str]:
    """Return the units and calendar of the time axis of a directory's files."""
    paths = sorted(Path(directory).glob("*.nc"))
    if not paths:
        raise FileNotFoundError(f"No netCDF files in {directory}")
    for path in paths[:MAX_FILES_TRIED]:
        try:
            with xr.open_dataset(path, decode_cf=False) as ds:
                if "time" in ds.variables and "units" in ds["time"].attrs:
                    attrs = ds["time"].attrs
                    return attrs["units"], attrs.get("calendar", "noleap")
        except OSError:
            continue
    raise ValueError(
        f"None of the first {MAX_FILES_TRIED} files in {directory} has a time "
        "axis with units."
    )


def days_since(units: str) -> str:
    """Return time units counted in days from the same reference date.

    CMOR writes a time axis in days from the reference date it is given.

    >>> days_since("common_years since 0001-01-01 00:00:00")
    'days since 0001-01-01 00:00:00'
    """
    if " since " not in units:
        raise ValueError(f"Time units {units!r} have no reference date.")
    return f"days since {units.split(' since ', 1)[1].strip()}"


def date_to_number(date: str, units: str, calendar: str) -> float:
    """Return a CIME date, yyyy-mm-dd, as a number in the given time units.

    >>> date_to_number("0181-01-01", "days since 0001-01-01", "noleap")
    65700.0
    """
    year, month, day = (int(part) for part in date.split("-"))
    calendar = calendar.lower()
    when = cftime.datetime(year, month, day, calendar=calendar)
    return float(cftime.date2num(when, units, calendar=calendar))


def start_date(env: dict[str, str]) -> str:
    """Return the date a case started on.

    A branch run continues the parent's dates, and CIME ignores RUN_STARTDATE.
    """
    if env.get("RUN_TYPE") == "branch":
        return env.get("RUN_REFDATE", "")
    return env.get("RUN_STARTDATE", "")


def continues_its_parent(case_name: str, env: dict[str, str]) -> bool:
    """Return whether a case carries on the run of the case it started from.

    Such a case starts on the date it was started from.  Another experiment
    may do that too, as esm-flat10-zec does from esm-flat10, so the two case
    names also have to agree up to their first full stop.  NorESM names the
    cases of one run that way: nHistGHGGaxg.LM.nor30b29a.r1i1p1f1.026.20261118
    carries on nHistGHGGaxg.LM.nor30b28.r1i1p1f1.010.20261030.

    >>> env = {"RUN_TYPE": "hybrid", "RUN_REFCASE": "nHist.LM.010",
    ...        "RUN_REFDATE": "1970-01-01", "RUN_STARTDATE": "1970-01-01"}
    >>> continues_its_parent("nHist.LM.026", env)
    True
    >>> continues_its_parent("nScen.LM.037", env)
    False
    """
    if env.get("RUN_TYPE") not in STARTS_FROM_A_CASE:
        return False
    parent, refdate = env.get("RUN_REFCASE"), env.get("RUN_REFDATE")
    if not parent or not refdate or start_date(env) != refdate:
        return False
    return case_name.split(".")[0].lower() == parent.split(".")[0].lower()


def first_case_of_run(case_dir: os.PathLike | str) -> Path:
    """Return the archive directory of the case a run started in.

    Each earlier case is looked for beside the case that started from it,
    under the name RUN_REFCASE gives.  A case that does not carry on another
    is its run's first case.
    """
    case_dir = Path(case_dir)
    seen = {case_dir.name}
    while True:
        env = read_env_run(case_dir)
        if not continues_its_parent(case_dir.name, env):
            return case_dir
        earlier = case_dir.parent / env["RUN_REFCASE"]
        if earlier.name in seen:
            raise ValueError(
                f"{case_dir.name} and {earlier.name} start from each other."
            )
        if not env_run_path(earlier).is_file():
            raise FileNotFoundError(
                f"{case_dir.name} carries on {earlier.name}, which has no "
                f"env_run.xml at {env_run_path(earlier)}. Name the first case "
                "of the run instead."
            )
        logger.info("%s carries on %s", case_dir.name, earlier.name)
        seen.add(earlier.name)
        case_dir = earlier


def run_start(
    case_dir: os.PathLike | str,
    first_case_dir: os.PathLike | str | None = None,
    follow_continuations: bool = False,
) -> dict | None:
    """Return where a case's run started from, or None for a run with no parent.

    The run's first case is ``first_case_dir`` when that is given.  Otherwise
    it is found with ``first_case_of_run`` when ``follow_continuations`` is
    set, and is ``case_dir`` itself when it is not.

    The dict holds the first case's archive directory as ``first_case_dir``,
    the parent's case name as ``parent_case``, the date in the parent as
    ``refdate`` and the date the run started on as ``startdate``.
    """
    if first_case_dir is None:
        first_case_dir = (
            first_case_of_run(case_dir) if follow_continuations else case_dir
        )
    first_case_dir = Path(first_case_dir)
    env = read_env_run(first_case_dir)
    if env.get("RUN_TYPE") not in STARTS_FROM_A_CASE:
        return None
    missing = [
        name
        for name in ("RUN_REFCASE", "RUN_REFDATE", "RUN_STARTDATE")
        if not env.get(name)
    ]
    if missing:
        raise ValueError(f"{env_run_path(first_case_dir)} has no value for {missing}.")
    return {
        "first_case_dir": first_case_dir,
        "parent_case": env["RUN_REFCASE"],
        "refdate": env["RUN_REFDATE"],
        "startdate": start_date(env),
    }


def parent_hist_dir(
    start: dict, realm: str, parent_case_dir: os.PathLike | str | None = None
) -> Path:
    """Return the directory holding the parent's history files for a realm.

    The parent's archive directory is taken to sit beside the run's first
    case, unless ``parent_case_dir`` says where it is.
    """
    if parent_case_dir is None:
        parent_case_dir = start["first_case_dir"].parent / start["parent_case"]
    return Path(parent_case_dir) / REALM_COMPONENT[realm] / "hist"


def attributes_from(
    start: dict,
    parent_units: str,
    parent_calendar: str,
    child_units: str,
    child_calendar: str,
) -> dict:
    """Return the branch attributes for one pair of time axes.

    ``start`` is what ``run_start`` returns.  The units are those of the
    parent's files and of the output being described.
    """
    parent_units = days_since(parent_units)
    return {
        "branch_method": "standard",
        "branch_time_in_parent": date_to_number(
            start["refdate"], parent_units, parent_calendar
        ),
        "branch_time_in_child": date_to_number(
            start["startdate"], days_since(child_units), child_calendar
        ),
        "parent_time_units": parent_units,
    }


def branch_attributes(
    case_dir: os.PathLike | str,
    realm: str,
    tsdir: os.PathLike | str,
    parent_case_dir: os.PathLike | str | None = None,
    *,
    first_case_dir: os.PathLike | str | None = None,
    follow_continuations: bool = False,
) -> dict:
    """Return the branch attributes of one realm's output for a case.

    ``case_dir`` is the case's archive directory and ``tsdir`` holds the
    realm's time series, the files the output's own time units come from.
    ``first_case_dir`` and ``follow_continuations`` say how the first case of
    the run is found, as in ``run_start``.  The parent's archive directory is
    taken to sit beside the first case under the name RUN_REFCASE gives,
    unless ``parent_case_dir`` says where it is.

    A startup run has no parent, and an empty dict is returned for it.
    """
    start = run_start(case_dir, first_case_dir, follow_continuations)
    if start is None:
        return {}
    parent_units, parent_calendar = time_units_and_calendar(
        parent_hist_dir(start, realm, parent_case_dir)
    )
    child_units, child_calendar = time_units_and_calendar(tsdir)
    return attributes_from(
        start, parent_units, parent_calendar, child_units, child_calendar
    )
