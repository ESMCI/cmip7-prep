"""Tests for scripts/fix_branch_attributes.py.

The run here is a historical run made in two cases.  hist.LM.010 started on
1850-01-01 from 0181-01-01 of its parent, and hist.LM.026 carried it on from
1970-01-01.  The output of hist.LM.026 names hist.LM.010 as its parent.
"""

import os
import sys

import pytest
import xarray as xr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
# pylint: disable=wrong-import-position
from fix_branch_attributes import BranchAttributes, correct_tree, read_header
from cmip7_prep.branch_time import run_start

PARENT_UNITS = "days since 0001-01-01 00:00:00"
CHILD_UNITS = "days since 1850-01-01 00:00:00"
WRONG = {
    "branch_time_in_parent": 120 * 365.0,
    "branch_time_in_child": 120 * 365.0,
    "parent_time_units": CHILD_UNITS,
}
RIGHT = {
    "branch_time_in_parent": 180 * 365.0,
    "branch_time_in_child": 0.0,
    "parent_time_units": PARENT_UNITS,
}


def _write_env_run(case_dir, **values):
    """Write a hybrid case's env_run.xml."""
    values = {"RUN_TYPE": "hybrid", **values}
    entries = "".join(
        f'<entry id="{name}" value="{value}"><type>char</type></entry>'
        for name, value in values.items()
    )
    path = case_dir / case_dir.name / "env_run.xml"
    path.parent.mkdir(parents=True)
    path.write_text(f'<file id="env_run.xml"><group id="run">{entries}</group></file>')


def _write_file(path, units=None, **attributes):
    """Write a file with the given global attributes and, with units, a time axis."""
    path.parent.mkdir(parents=True, exist_ok=True)
    variables = {}
    if units:
        variables["time"] = xr.Variable(
            "time", [15.5], {"units": units, "calendar": "noleap"}
        )
    xr.Dataset(variables, attrs=attributes).to_netcdf(path)


@pytest.fixture(name="run")
def run_fixture(tmp_path):
    """Return an archive, the output of the second case and its branch attributes."""
    _write_env_run(
        tmp_path / "hist.LM.010",
        RUN_STARTDATE="1850-01-01",
        RUN_REFCASE="parent",
        RUN_REFDATE="0181-01-01",
    )
    _write_env_run(
        tmp_path / "hist.LM.026",
        RUN_STARTDATE="1970-01-01",
        RUN_REFCASE="hist.LM.010",
        RUN_REFDATE="1970-01-01",
    )
    _write_file(tmp_path / "parent" / "ice" / "hist" / "parent.h.nc", PARENT_UNITS)
    outdir = tmp_path / "out"
    _write_file(outdir / "timeseries" / "seaIce" / "series.nc", CHILD_UNITS)
    start = run_start(tmp_path / "hist.LM.026", follow_continuations=True)
    return outdir, BranchAttributes(start, outdir)


def test_a_wrong_file_is_only_reported_without_apply(run):
    """The file keeps the attributes it had."""
    outdir, branch = run
    path = outdir / "cmor" / "siconc.nc"
    _write_file(path, CHILD_UNITS, realm="seaIce", **WRONG)

    counts = correct_tree(outdir / "cmor", branch, apply=False)

    assert counts["wrong"] == 1
    assert counts["corrected"] == 0
    assert read_header(path)["attributes"] == WRONG


def test_a_wrong_file_is_corrected_with_apply(run):
    """The three attributes are those of the run's first case."""
    outdir, branch = run
    path = outdir / "cmor" / "siconc.nc"
    _write_file(path, CHILD_UNITS, realm="seaIce ocean", **WRONG)

    counts = correct_tree(outdir / "cmor", branch, apply=True)

    assert counts["corrected"] == 1
    assert read_header(path)["attributes"] == RIGHT
    with xr.open_dataset(path, decode_times=False) as dataset:
        assert dataset.attrs["realm"] == "seaIce ocean"
        assert dataset["time"].values[0] == 15.5


def test_a_file_counts_the_child_time_on_its_own_axis(run):
    """A file counting from 1970-01-01 has the run's start before its origin."""
    outdir, branch = run
    path = outdir / "cmor" / "siconc.nc"
    _write_file(path, "days since 1970-01-01 00:00:00", realm="seaIce", **WRONG)

    correct_tree(outdir / "cmor", branch, apply=True)

    assert read_header(path)["attributes"]["branch_time_in_child"] == -120 * 365.0


def test_a_file_without_a_time_axis_uses_the_time_series_units(run):
    """A time-invariant file has no axis of its own to count on."""
    outdir, branch = run
    path = outdir / "cmor" / "areacello.nc"
    _write_file(path, realm="seaIce", **WRONG)

    correct_tree(outdir / "cmor", branch, apply=True)

    assert read_header(path)["attributes"] == RIGHT


def test_a_right_file_and_a_file_without_the_attributes_are_left_alone(run):
    """Neither is written to."""
    outdir, branch = run
    _write_file(outdir / "cmor" / "right.nc", CHILD_UNITS, realm="seaIce", **RIGHT)
    _write_file(outdir / "cmor" / "plain.nc", CHILD_UNITS, realm="seaIce")

    counts = correct_tree(outdir / "cmor", branch, apply=True)

    assert counts["right"] == 1
    assert counts["without"] == 1
    assert counts["wrong"] == 0


def test_a_file_of_an_unknown_realm_is_left_alone(run):
    """It is counted, and the run goes on to the next file."""
    outdir, branch = run
    path = outdir / "cmor" / "odd.nc"
    _write_file(path, CHILD_UNITS, realm="elsewhere", **WRONG)

    counts = correct_tree(outdir / "cmor", branch, apply=True)

    assert counts["unread"] == 1
    assert read_header(path)["attributes"] == WRONG
