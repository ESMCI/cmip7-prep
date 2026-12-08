"""Tests for the branch attributes read from a case and its parent.

The cases here are a historical run started on 1850-01-01 from 0181-01-01 of
its parent, with the parent counting days from its own year 1.
"""

import pytest
import xarray as xr

from cmip7_prep.branch_time import (
    branch_attributes,
    continues_its_parent,
    date_to_number,
    days_since,
    first_case_of_run,
    read_env_run,
    time_units_and_calendar,
)

PARENT_UNITS = "days since 0001-01-01 00:00:00"
CHILD_UNITS = "days since 1850-01-01 00:00:00"


def _write_env_run(case_dir, run_type="hybrid", **changed):
    """Write the four env_run.xml entries the branch attributes come from."""
    values = {
        "RUN_TYPE": run_type,
        "RUN_STARTDATE": "1850-01-01",
        "RUN_REFCASE": "parent",
        "RUN_REFDATE": "0181-01-01",
        **changed,
    }
    entries = "".join(
        f'<entry id="{name}" value="{value}"><type>char</type></entry>'
        for name, value in values.items()
    )
    path = case_dir / case_dir.name / "env_run.xml"
    path.parent.mkdir(parents=True)
    path.write_text(f'<file id="env_run.xml"><group id="run">{entries}</group></file>')


def _write_time_file(directory, units, calendar="noleap"):
    """Write a file whose time axis has the given units."""
    directory.mkdir(parents=True, exist_ok=True)
    time = xr.Variable("time", [15.5], {"units": units, "calendar": calendar})
    xr.Dataset({"time": time}).to_netcdf(directory / "case.h0.0001-01.nc")


@pytest.fixture(name="archive")
def archive_fixture(tmp_path):
    """Return an archive holding a child case, its time series and its parent."""
    _write_env_run(tmp_path / "child")
    _write_time_file(tmp_path / "parent" / "ice" / "hist", PARENT_UNITS)
    _write_time_file(tmp_path / "timeseries", CHILD_UNITS)
    return tmp_path


def test_env_run_entries_are_read_by_id(archive):
    """Each entry's value is found under its id."""
    env = read_env_run(archive / "child")

    assert env["RUN_REFCASE"] == "parent"
    assert env["RUN_REFDATE"] == "0181-01-01"


def test_a_case_without_env_run_is_reported(tmp_path):
    """The error names the file that was looked for."""
    with pytest.raises(FileNotFoundError, match="env_run.xml"):
        read_env_run(tmp_path / "child")


def test_time_units_are_read_from_a_file_in_the_directory(archive):
    """The units and calendar are the time variable's attributes."""
    units, calendar = time_units_and_calendar(archive / "parent" / "ice" / "hist")

    assert units == PARENT_UNITS
    assert calendar == "noleap"


def test_a_directory_without_files_is_reported(tmp_path):
    """The error names the directory that held no files."""
    with pytest.raises(FileNotFoundError, match="No netCDF files"):
        time_units_and_calendar(tmp_path)


def test_units_without_a_reference_date_are_rejected():
    """A number of days needs a date to count from."""
    with pytest.raises(ValueError, match="no reference date"):
        days_since("days")


def test_an_upper_case_calendar_is_accepted():
    """MOM6 writes its calendar as NOLEAP."""
    assert date_to_number("0002-01-01", "days since 0001-01-01", "NOLEAP") == 365.0


def test_the_parent_date_is_in_the_parent_units(archive):
    """RUN_REFDATE is counted from the parent's reference date."""
    branch = branch_attributes(archive / "child", "seaIce", archive / "timeseries")

    assert branch["parent_time_units"] == PARENT_UNITS
    assert branch["branch_time_in_parent"] == 180 * 365.0


def test_the_child_date_is_in_the_child_units(archive):
    """RUN_STARTDATE is counted from the reference date of the time series."""
    branch = branch_attributes(archive / "child", "seaIce", archive / "timeseries")

    assert branch["branch_method"] == "standard"
    assert branch["branch_time_in_child"] == 0.0


def test_the_parent_can_be_somewhere_else(archive):
    """A parent archived elsewhere is named instead of being looked for."""
    _write_time_file(archive / "elsewhere" / "ice" / "hist", "days since 0101-01-01")

    branch = branch_attributes(
        archive / "child", "seaIce", archive / "timeseries", archive / "elsewhere"
    )

    assert branch["branch_time_in_parent"] == 80 * 365.0


def test_a_branch_run_starts_on_the_parent_date(tmp_path):
    """CIME ignores RUN_STARTDATE for a branch run."""
    _write_env_run(tmp_path / "child", run_type="branch")
    _write_time_file(tmp_path / "parent" / "ice" / "hist", PARENT_UNITS)
    _write_time_file(tmp_path / "timeseries", PARENT_UNITS)

    branch = branch_attributes(tmp_path / "child", "seaIce", tmp_path / "timeseries")

    assert branch["branch_time_in_child"] == branch["branch_time_in_parent"]


def test_a_startup_run_has_no_branch_attributes(tmp_path):
    """A startup run has no parent, so the defaults are left as they are."""
    _write_env_run(tmp_path / "child", run_type="startup")

    assert not branch_attributes(tmp_path / "child", "seaIce", tmp_path / "timeseries")


# A historical run made in two cases: hist.LM.010 started from the parent, and
# hist.LM.026 carried it on from 1970-01-01.
FIRST_CASE = "hist.LM.010"
SECOND_CASE = "hist.LM.026"


@pytest.fixture(name="two_cases")
def two_cases_fixture(tmp_path):
    """Return an archive holding a run made in two cases, and its parent."""
    _write_env_run(tmp_path / FIRST_CASE)
    _write_env_run(
        tmp_path / SECOND_CASE,
        RUN_STARTDATE="1970-01-01",
        RUN_REFCASE=FIRST_CASE,
        RUN_REFDATE="1970-01-01",
    )
    _write_time_file(tmp_path / "parent" / "ice" / "hist", PARENT_UNITS)
    _write_time_file(tmp_path / FIRST_CASE / "ice" / "hist", CHILD_UNITS)
    _write_time_file(tmp_path / "timeseries", CHILD_UNITS)
    return tmp_path


def test_a_case_carries_on_the_case_of_the_same_name_and_date():
    """The names agree up to the first full stop, whatever their case."""
    env = {
        "RUN_TYPE": "hybrid",
        "RUN_STARTDATE": "1970-01-01",
        "RUN_REFCASE": "nHist.LM.010",
        "RUN_REFDATE": "1970-01-01",
    }

    assert continues_its_parent("nHist.LM.026", env)
    assert continues_its_parent("NHIST.LM.026", env)
    assert not continues_its_parent("nScen.LM.037", env)
    assert not continues_its_parent(
        "nHist.LM.026", {**env, "RUN_STARTDATE": "1850-01-01"}
    )
    assert not continues_its_parent("nHist.LM.026", {**env, "RUN_TYPE": "startup"})


def test_a_branch_run_of_the_same_name_carries_on_its_parent():
    """A branch run starts on RUN_REFDATE whatever RUN_STARTDATE says."""
    env = {
        "RUN_TYPE": "branch",
        "RUN_STARTDATE": "0001-01-01",
        "RUN_REFCASE": "n1850.LM.002",
        "RUN_REFDATE": "0171-01-01",
    }

    assert continues_its_parent("n1850.LM.011", env)


def test_the_first_case_of_a_run_is_found(two_cases):
    """The second case leads back to the first, which leads no further."""
    assert first_case_of_run(two_cases / SECOND_CASE) == two_cases / FIRST_CASE
    assert first_case_of_run(two_cases / FIRST_CASE) == two_cases / FIRST_CASE


def test_a_later_case_has_the_parent_of_the_first_case(two_cases):
    """The run started on 1850-01-01 from 0181-01-01 of the parent."""
    branch = branch_attributes(
        two_cases / SECOND_CASE,
        "seaIce",
        two_cases / "timeseries",
        follow_continuations=True,
    )

    assert branch["parent_time_units"] == PARENT_UNITS
    assert branch["branch_time_in_parent"] == 180 * 365.0
    assert branch["branch_time_in_child"] == 0.0


def test_the_case_before_is_the_parent_when_cases_are_not_followed(two_cases):
    """The attributes are then those of the case itself."""
    branch = branch_attributes(
        two_cases / SECOND_CASE, "seaIce", two_cases / "timeseries"
    )

    assert branch["parent_time_units"] == CHILD_UNITS
    assert branch["branch_time_in_parent"] == 120 * 365.0


def test_the_first_case_can_be_named(two_cases):
    """A named first case is used without looking for one."""
    branch = branch_attributes(
        two_cases / SECOND_CASE,
        "seaIce",
        two_cases / "timeseries",
        first_case_dir=two_cases / FIRST_CASE,
    )

    assert branch["branch_time_in_parent"] == 180 * 365.0


def test_an_earlier_case_that_is_not_archived_is_reported(tmp_path):
    """The error says which case is missing and what to do."""
    _write_env_run(
        tmp_path / SECOND_CASE,
        RUN_STARTDATE="1970-01-01",
        RUN_REFCASE=FIRST_CASE,
        RUN_REFDATE="1970-01-01",
    )

    with pytest.raises(FileNotFoundError, match="Name the first case"):
        first_case_of_run(tmp_path / SECOND_CASE)
