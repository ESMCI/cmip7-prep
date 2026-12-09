#!/usr/bin/env python3
"""Correct the branch attributes in CMOR output that is already written.

The branch attributes of a run made in several cases come from its first
case.  Use this on output whose attributes name the case before as the parent.
It works out branch_time_in_parent, branch_time_in_child and parent_time_units
for every file under <outdir>/cmor, as cmor_driver.py would write them, and
reports the files where they differ.  With --apply it rewrites those three
attributes in the file's header.  The data is not touched.

    python scripts/fix_branch_attributes.py --model noresm \\
        --case-dir <case> --outdir <outdir>
    python scripts/fix_branch_attributes.py --model noresm \\
        --case-dir <case> --outdir <outdir> --apply

branch_time_in_child is counted on the file's own time axis.  A file with no
time axis takes the time units of its realm's time series.  A file without the
attributes is left alone.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter
from pathlib import Path

import netCDF4

_LOCAL_PATH = Path(__file__).resolve().parent
sys.path.insert(0, str(_LOCAL_PATH.parent / "src"))

# pylint: disable=wrong-import-position
from cmip7_prep.branch_time import (
    attributes_from,
    parent_hist_dir,
    run_start,
    time_units_and_calendar,
)
from cmip7_prep.reference_run import REALM_COMPONENT

logger = logging.getLogger("fix_branch_attributes")

ATTRIBUTES = ("branch_time_in_parent", "branch_time_in_child", "parent_time_units")

# How many files are read between two lines saying how far the run has got.
PROGRESS_EVERY = 5000


def read_header(path: Path) -> dict:
    """Return what a file's header says about its realm, time axis and branch.

    ``attributes`` holds the branch attributes the file has.
    """
    with netCDF4.Dataset(path, "r") as dataset:
        present = set(dataset.ncattrs())
        time = dataset.variables.get("time")
        return {
            "realm": dataset.getncattr("realm") if "realm" in present else None,
            "time_units": getattr(time, "units", None),
            "calendar": getattr(time, "calendar", "noleap"),
            "attributes": {
                name: plain(dataset.getncattr(name))
                for name in ATTRIBUTES
                if name in present
            },
        }


def plain(value):
    """Return an attribute value as a Python float or str."""
    return value if isinstance(value, str) else float(value)


def write_attributes(path: Path, attributes: dict) -> None:
    """Rewrite the branch attributes in a file's header."""
    with netCDF4.Dataset(path, mode="a") as dataset:
        for name, value in attributes.items():
            dataset.setncattr(name, value)


def realm_of(header: dict) -> str | None:
    """Return the first realm a file names that has a model component.

    A file may name more than one realm, as "seaIce ocean".
    """
    for realm in str(header["realm"] or "").split():
        if realm in REALM_COMPONENT:
            return realm
    return None


class BranchAttributes:
    """The branch attributes of a run's files, worked out file by file.

    The parent's time units are read once for each model component, and the
    units of a realm's time series once for each realm.
    """

    def __init__(self, start: dict, outdir: Path, parent_case_dir=None):
        self.start = start
        self.outdir = Path(outdir)
        self.parent_case_dir = parent_case_dir
        self._parent_axes: dict[str, tuple[str, str]] = {}
        self._series_axes: dict[str, tuple[str, str]] = {}

    def parent_axis(self, realm: str) -> tuple[str, str]:
        """Return the units and calendar of the parent's files for a realm."""
        component = REALM_COMPONENT[realm]
        if component not in self._parent_axes:
            self._parent_axes[component] = time_units_and_calendar(
                parent_hist_dir(self.start, realm, self.parent_case_dir)
            )
        return self._parent_axes[component]

    def series_axis(self, realm: str) -> tuple[str, str]:
        """Return the units and calendar of a realm's time series."""
        if realm not in self._series_axes:
            self._series_axes[realm] = time_units_and_calendar(
                self.outdir / "timeseries" / realm
            )
        return self._series_axes[realm]

    def for_file(self, header: dict) -> dict:
        """Return the three branch attributes a file should have."""
        realm = realm_of(header)
        if realm is None:
            raise ValueError(f"its realm, {header['realm']!r}, has no model component")
        if header["time_units"]:
            child_axis = (header["time_units"], header["calendar"])
        else:
            child_axis = self.series_axis(realm)
        wanted = attributes_from(self.start, *self.parent_axis(realm), *child_axis)
        return {name: wanted[name] for name in ATTRIBUTES}


def correct_tree(cmor_root: Path, branch: BranchAttributes, apply: bool) -> Counter:
    """Correct the files under a CMOR output directory and return the counts.

    The counts are of the files that were ``right`` already, ``wrong``,
    ``corrected``, ``without`` the attributes and ``unread``.  Each distinct
    change is logged once, with the number of files it applies to.
    """
    counts: Counter = Counter()
    changes: Counter = Counter()
    for number, path in enumerate(sorted(cmor_root.rglob("*.nc")), start=1):
        if number % PROGRESS_EVERY == 0:
            logger.info("%d files read", number)
        try:
            header = read_header(path)
            if not header["attributes"]:
                counts["without"] += 1
                continue
            wanted = branch.for_file(header)
        except (OSError, ValueError, KeyError) as exc:
            logger.error("Left %s alone: %s", path, exc)
            counts["unread"] += 1
            continue
        if header["attributes"] == wanted:
            counts["right"] += 1
            continue
        counts["wrong"] += 1
        changes[(_shown(header["attributes"]), _shown(wanted))] += 1
        if not apply:
            continue
        try:
            write_attributes(path, wanted)
            written = read_header(path)["attributes"]
        except OSError as exc:
            logger.error("Could not rewrite %s: %s", path, exc)
            counts["unread"] += 1
            continue
        if written == wanted:
            counts["corrected"] += 1
        else:
            logger.error("%s still has %s", path, _shown(written))
            counts["unread"] += 1

    for (old, new), files in sorted(changes.items()):
        logger.info("%d file(s): %s -> %s", files, old, new)
    return counts


def _shown(attributes: dict) -> str:
    """Return the branch attributes as one short line."""
    return ", ".join(f"{name}={attributes.get(name)!r}" for name in ATTRIBUTES)


def parse_arguments():
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    parser.add_argument(
        "--model",
        choices=["cesm", "noresm"],
        required=True,
        help=(
            "Model the output is from. For noresm the first case of the run "
            "is found by following RUN_REFCASE back from --case-dir, as "
            "cmor_driver.py does."
        ),
    )
    parser.add_argument(
        "--case-dir",
        required=True,
        help="Archived case root of the case the output was made from.",
    )
    parser.add_argument(
        "--outdir",
        required=True,
        help="Output directory of the run. It holds timeseries/ and cmor/.",
    )
    parser.add_argument(
        "--first-case-dir",
        default=None,
        help=(
            "Archived case root of the first case of the run. (default: as "
            "cmor_driver.py finds it)"
        ),
    )
    parser.add_argument(
        "--parent-case-dir",
        default=None,
        help=(
            "Archived case root of the parent run. (default: the directory "
            "named RUN_REFCASE beside the first case of the run)"
        ),
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Rewrite the attributes. Without this the changes are only reported.",
    )
    return parser.parse_args()


def main() -> int:
    """Report or correct the branch attributes of a run's CMOR output."""
    args = parse_arguments()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    outdir = Path(args.outdir).expanduser().resolve()
    cmor_root = outdir / "cmor"
    if not cmor_root.is_dir():
        logger.error("No such CMOR output directory: %s", cmor_root)
        return 2
    try:
        start = run_start(
            args.case_dir,
            args.first_case_dir,
            follow_continuations=args.model == "noresm",
        )
    except (FileNotFoundError, ValueError) as exc:
        logger.error("Cannot work out where the run started: %s", exc)
        return 2
    if start is None:
        logger.info("The run has no parent, so there is nothing to correct.")
        return 0
    logger.info(
        "The run started on %s in %s, from %s of %s.",
        start["startdate"],
        start["first_case_dir"].name,
        start["refdate"],
        start["parent_case"],
    )

    branch = BranchAttributes(start, outdir, args.parent_case_dir)
    counts = correct_tree(cmor_root, branch, args.apply)
    logger.info(
        "%d right already, %d wrong, %d corrected, %d without the attributes, "
        "%d left alone after an error.",
        counts["right"],
        counts["wrong"],
        counts["corrected"],
        counts["without"],
        counts["unread"],
    )
    if counts["wrong"] and not args.apply:
        logger.info("Nothing was changed. Add --apply to rewrite the attributes.")
    return 1 if counts["unread"] else 0


if __name__ == "__main__":
    sys.exit(main())
