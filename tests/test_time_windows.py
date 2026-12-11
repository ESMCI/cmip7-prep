"""Tests for splitting a run into windows of years."""

import cftime
import numpy as np
import pytest
import xarray as xr

from cmip7_prep.time_windows import (
    has_time_bounds,
    is_stamped_at_end,
    needs_years,
    select_years,
    stamp_years,
    year_range,
    year_windows,
)


def _dataset(years, calendar="noleap"):
    """A dataset with one time per year given, plus a field and a static one."""
    times = [cftime.datetime(year, 7, 1, calendar=calendar) for year in years]
    return xr.Dataset(
        {
            "T": ("time", np.arange(len(times), dtype="f4")),
            "area": ((), 1.0),
        },
        coords={"time": times},
    )


def _stamped_at_end(years, calendar="noleap"):
    """A dataset of yearly records, each stamped on 1 January after its year."""
    times = [cftime.datetime(year + 1, 1, 1, calendar=calendar) for year in years]
    return xr.Dataset(
        {"flux": ("time", np.arange(len(times), dtype="f4"))},
        coords={"time": times},
    )


class TestYearWindows:
    """Tests for reading the window specification."""

    def test_an_even_split(self):
        """Fifty years in tens is five windows."""
        assert year_windows("1:50:10") == [
            (1, 10),
            (11, 20),
            (21, 30),
            (31, 40),
            (41, 50),
        ]

    def test_a_short_final_window(self):
        """The last window stops at the last year rather than overrunning."""
        assert year_windows("1:25:10") == [(1, 10), (11, 20), (21, 25)]

    def test_an_increment_covering_everything_gives_one_window(self):
        """Which writes a single file, as before windows existed."""
        assert year_windows("1526:1535:10") == [(1526, 1535)]

    def test_one_year_at_a_time(self):
        """An increment of one is a window per year."""
        assert year_windows("5:7:1") == [(5, 5), (6, 6), (7, 7)]

    @pytest.mark.parametrize(
        "spec", ["1:50", "1:50:10:2", "", "a:50:10", "1:b:10", "1:50:c"]
    )
    def test_a_malformed_specification_is_refused(self, spec):
        """Better to refuse than to guess at what was meant."""
        with pytest.raises(ValueError):
            year_windows(spec)

    def test_an_increment_of_zero_is_refused(self):
        """It would cover no years and loop forever."""
        with pytest.raises(ValueError, match="covers no years"):
            year_windows("1:50:0")

    def test_a_backwards_range_is_refused(self):
        """50 to 1 is a mistake, not an empty run."""
        with pytest.raises(ValueError, match="before"):
            year_windows("50:1:10")


class TestYearRange:
    """Tests for reading a range of years."""

    def test_a_range(self):
        """The two years come back as numbers."""
        assert year_range("296:300") == (296, 300)

    def test_one_year(self):
        """The same year twice names that year alone."""
        assert year_range("300:300") == (300, 300)

    @pytest.mark.parametrize("spec", ["296", "296:300:5", "", "a:300", "296:b"])
    def test_a_malformed_range_is_refused(self, spec):
        """A range is two numbers with a colon between them."""
        with pytest.raises(ValueError):
            year_range(spec)

    def test_a_backwards_range_is_refused(self):
        """300 to 296 holds no years."""
        with pytest.raises(ValueError, match="before"):
            year_range("300:296")


class TestSelectYears:
    """Tests for taking one window out of a dataset."""

    def test_only_the_window_comes_back(self):
        """The years asked for, by the dataset's own time axis."""
        chosen = select_years(_dataset(range(1, 21)), 1, 10)
        assert chosen["time"].dt.year.values.tolist() == list(range(1, 11))

    def test_both_ends_are_included(self):
        """1 to 10 means 1 and 10 are in it."""
        chosen = select_years(_dataset(range(1, 21)), 11, 20)
        years = chosen["time"].dt.year.values
        assert years.min() == 11 and years.max() == 20

    def test_an_empty_window_gives_none(self):
        """Asking for years the case does not have says so."""
        assert select_years(_dataset(range(1, 11)), 41, 50) is None

    def test_a_partly_covered_window_gives_what_there_is(self):
        """A case ending mid-window is not an error."""
        chosen = select_years(_dataset(range(1, 16)), 11, 20)
        assert chosen["time"].dt.year.values.tolist() == [11, 12, 13, 14, 15]

    def test_a_dataset_without_time_is_passed_through(self):
        """Nothing to select; a time-invariant field is whole already."""
        static = xr.Dataset({"area": ((), 1.0)})
        assert select_years(static, 1, 10) is static

    def test_a_static_variable_survives_the_selection(self):
        """Selecting on time must not drop what has no time."""
        chosen = select_years(_dataset(range(1, 21)), 1, 10)
        assert "area" in chosen.data_vars

    @pytest.mark.parametrize("calendar", ["noleap", "360_day", "standard"])
    def test_any_calendar(self, calendar):
        """The years come from the axis, so the calendar does not matter."""
        chosen = select_years(_dataset(range(1, 21), calendar=calendar), 5, 7)
        assert chosen["time"].dt.year.values.tolist() == [5, 6, 7]


class TestSelectYearsStampedAtEnd:
    """Tests for records stamped at the end of their period, as CISM's are."""

    def test_a_time_belongs_to_the_year_that_ends_at_it(self):
        """The window 1970-1979 holds the records stamped 1971 to 1980."""
        chosen = select_years(
            _stamped_at_end(range(1965, 1990)), 1970, 1979, stamped_at_end=True
        )
        assert chosen["time"].dt.year.values.tolist() == list(range(1971, 1981))

    def test_the_record_at_the_start_of_the_run_is_left_out(self):
        """A run starting in 1970 writes a record stamped 1970-01-01. It
        belongs to 1969, which no window of the run holds."""
        run = _stamped_at_end(range(1969, 1980))
        chosen = select_years(run, 1970, 1979, stamped_at_end=True)
        assert chosen["flux"].values.tolist() == list(range(1, 11))

    def test_without_the_flag_the_stamp_year_decides(self):
        """Other components stamp inside the period, and are not shifted."""
        chosen = select_years(_stamped_at_end(range(1965, 1990)), 1970, 1979)
        assert chosen["time"].dt.year.values.tolist() == list(range(1970, 1980))

    @pytest.mark.parametrize("calendar", ["noleap", "360_day", "standard"])
    def test_any_calendar(self, calendar):
        """The year before a 1 January stamp is the same in every calendar."""
        chosen = select_years(
            _stamped_at_end(range(1, 21), calendar=calendar),
            5,
            7,
            stamped_at_end=True,
        )
        assert chosen["time"].dt.year.values.tolist() == [6, 7, 8]

    def test_a_window_after_the_last_record_gives_none(self):
        """The last record of a run ending in 1979 is stamped 1980-01-01."""
        run = _stamped_at_end(range(1970, 1980))
        assert select_years(run, 1980, 1989, stamped_at_end=True) is None


class TestHasTimeBounds:
    """Tests for finding the bounds of a time axis."""

    def test_a_dataset_without_bounds(self):
        """CISM history files carry none."""
        assert not has_time_bounds(_stamped_at_end(range(1, 4)))

    @pytest.mark.parametrize("name", ["time_bounds", "time_bnds"])
    def test_the_usual_names_are_found(self, name):
        """The two names the components use."""
        dataset = _dataset(range(1, 4))
        dataset[name] = (("time", "nbnd"), np.zeros((3, 2)))
        assert has_time_bounds(dataset)

    def test_the_name_in_the_bounds_attribute_is_found(self):
        """A time axis may name its bounds anything."""
        dataset = _dataset(range(1, 4))
        dataset["tb"] = (("time", "nbnd"), np.zeros((3, 2)))
        dataset["time"].attrs["bounds"] = "tb"
        assert has_time_bounds(dataset)

    def test_a_named_variable_that_is_absent_does_not_count(self):
        """The attribute alone is not bounds."""
        dataset = _dataset(range(1, 4))
        dataset["time"].attrs["bounds"] = "tb"
        assert not has_time_bounds(dataset)

    def test_a_dataset_without_time(self):
        """A time-invariant field has no time bounds."""
        assert not has_time_bounds(xr.Dataset({"area": ((), 1.0)}))


class TestIsStampedAtEnd:
    """Tests for recognising output stamped at the end of its period."""

    def test_land_ice_without_bounds(self):
        """CISM writes no time bounds."""
        assert is_stamped_at_end("landIce", _stamped_at_end(range(1, 4)))

    def test_land_ice_with_bounds(self):
        """Bounds say which period a time holds, so nothing is assumed."""
        dataset = _stamped_at_end(range(1, 4))
        dataset["time_bounds"] = (("time", "nbnd"), np.zeros((3, 2)))
        assert not is_stamped_at_end("landIce", dataset)

    def test_another_realm_without_bounds(self):
        """Only land ice is stamped this way."""
        assert not is_stamped_at_end("atmos", _stamped_at_end(range(1, 4)))


class TestStampYears:
    """Tests for the stamps that hold a span of years."""

    def test_stamped_at_end_is_one_year_later(self):
        """1970 to 1979 is held by the stamps of 1971 to 1980."""
        assert stamp_years(1970, 1979, stamped_at_end=True) == (1971, 1980)

    def test_otherwise_the_years_themselves(self):
        """Other output is stamped in the year it holds."""
        assert stamp_years(1970, 1979) == (1970, 1979)

    def test_the_two_steps_agree(self):
        """The stamps collected for a window are the ones selected from it."""
        run = _stamped_at_end(range(1969, 1992))
        chosen = select_years(run, 1970, 1979, stamped_at_end=True)
        first, last = stamp_years(1970, 1979, stamped_at_end=True)
        assert chosen["time"].dt.year.values.tolist() == list(range(first, last + 1))


class TestNeedsYears:
    """Tests for the realms processed only with their years given."""

    def test_land_ice_does(self):
        """Its start record is told from output by the years alone."""
        assert needs_years("landIce")

    @pytest.mark.parametrize("realm", ["atmos", "land", "seaIce"])
    def test_other_realms_do_not(self, realm):
        """Their history files carry time bounds."""
        assert not needs_years(realm)
