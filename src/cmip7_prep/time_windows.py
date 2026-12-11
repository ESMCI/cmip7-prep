"""Split a run into windows of years, and take one window out of a dataset.

CMORization writes one output file per window, so ``--years 1:50:10`` gives
five ten-year files rather than one fifty-year file. A window is spelled the
same way ``gen_timeseries.py --years-spec`` spells it, so the same argument
serves both scripts.

The dataset's own time axis decides which times belong to a window. A renamed
file makes no difference, and neither do time series built in pieces of a
different size.

CISM stamps a year's record at the end of that year: the record stamped
1971-01-01 holds 1970. ``is_stamped_at_end`` recognises such output. Both
steps then place each time in the year that ends at it: ``stamp_years`` gives
the time series step the stamps to collect, and ``select_years`` is told so
with ``stamped_at_end``.
"""

from __future__ import annotations

import datetime

import numpy as np


def year_windows(spec: str) -> list[tuple[int, int]]:
    """Turn ``"first:last:increment"`` into one (first, last) pair per window.

    ``"1:50:10"`` gives ``[(1, 10), (11, 20), (21, 30), (31, 40), (41, 50)]``.
    A final window is short rather than overrunning, so ``"1:25:10"`` ends
    with ``(21, 25)``. An increment covering the whole range gives one window.
    """
    parts = str(spec).split(":")
    if len(parts) != 3:
        raise ValueError(
            f"--years takes first:last:increment, for example 1:50:10, not {spec!r}"
        )
    try:
        first, last, increment = (int(part) for part in parts)
    except ValueError as exc:
        raise ValueError(f"--years: {spec!r} has a part that is not a number") from exc
    if increment < 1:
        raise ValueError(f"--years: an increment of {increment} covers no years")
    if last < first:
        raise ValueError(f"--years: {last} is before {first}")
    return [
        (start, min(start + increment - 1, last))
        for start in range(first, last + 1, increment)
    ]


def year_range(spec: str) -> tuple[int, int]:
    """Turn ``"first:last"`` into a (first, last) pair of years.

    ``"296:300"`` gives ``(296, 300)``, and ``"300:300"`` names one year.
    """
    parts = str(spec).split(":")
    if len(parts) != 2:
        raise ValueError(
            f"A range of years is first:last, such as 296:300, not {spec!r}"
        )
    try:
        first, last = (int(part) for part in parts)
    except ValueError as exc:
        raise ValueError(f"{spec!r} has a part that is not a number") from exc
    if last < first:
        raise ValueError(f"{spec!r}: {last} is before {first}")
    return first, last


def has_time_bounds(dataset) -> bool:
    """Say whether a dataset carries bounds for its time axis.

    The bounds are the variable its time coordinate names in a ``bounds``
    attribute, or one called ``time_bounds`` or ``time_bnds``.
    """
    names = ["time_bounds", "time_bnds"]
    if "time" in dataset.variables:
        names.append(dataset["time"].attrs.get("bounds"))
    return any(name in dataset.variables for name in names if name)


def is_stamped_at_end(realm: str, dataset) -> bool:
    """Say whether a realm's times mark the end of the period they hold.

    Land ice without time bounds is the one case: CISM writes no bounds and
    stamps a year's record on 1 January of the next year.
    """
    return realm == "landIce" and not has_time_bounds(dataset)


# Said by every script that refuses land ice without its years.
YEARS_NEEDED = (
    "Land ice is processed only with the years to take given, for example "
    "1970:1979:10. CISM stamps a year's record at the end of that year, and "
    "without the years the record it writes at the start of a run is taken "
    "for a year of output."
)


def needs_years(realm: str) -> bool:
    """Say whether a realm is processed only with the years to take given.

    Land ice is. The years say which stamps hold output of the run, and that
    leaves out the record CISM writes at the start of a run.
    """
    return realm == "landIce"


def stamp_years(first: int, last: int, stamped_at_end: bool = False):
    """Return the first and last year of the stamps that hold years first..last.

    Yearly output stamped at the end of its year is stamped one year later, so
    1970..1979 is held by the stamps of 1971..1980. Other output is stamped in
    the year it holds.
    """
    if stamped_at_end:
        return first + 1, last + 1
    return first, last


def select_years(dataset, first: int, last: int, stamped_at_end: bool = False):
    """Return the part of a dataset whose times fall in the years first..last.

    The years come from the time axis itself, so the calendar and the way the
    time series files were split make no difference. The result is None when
    the window holds nothing, and the caller then says so rather than writing
    an empty file.

    With ``stamped_at_end`` a time marks the end of its period, so it belongs
    to the year that ends at it: 1971-01-01 is in 1970. The record a model
    writes at the start of a run then belongs to the year before the run, and
    no window of the run's own years holds it.
    """
    if "time" not in getattr(dataset, "dims", ()):
        return dataset
    times = dataset["time"].to_index()
    if stamped_at_end:
        times = times - datetime.timedelta(seconds=1)
    years = np.asarray(times.year)
    keep = np.flatnonzero((years >= first) & (years <= last))
    if keep.size == 0:
        return None
    return dataset.isel(time=keep)
