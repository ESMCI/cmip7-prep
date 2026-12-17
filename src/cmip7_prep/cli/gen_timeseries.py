#!/usr/bin/env python3

"""
script: generate time series for all input files in a direcory
"""

# ++++++++++++++++++++++++++++++
# Import python modules
# ++++++++++++++++++++++++++++++

import os

# Must precede the numpy import: see the same block in cmor_driver.py.
for _var in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_var, "1")

import logging
import sys
import argparse
import logging
from concurrent.futures import ProcessPoolExecutor

# Determine local directory path:
_LOCAL_PATH = os.path.dirname(os.path.abspath(__file__))

from pathlib import Path

from cmip7_prep.mapping_compat import Mapping
from cmip7_prep.step_exit import A_FREQUENCY_IS_EMPTY
from cmip7_prep.worker_lifetime import die_with_parent
from cmip7_prep.pipeline import _collect_required_model_vars

# Time series generation imports
import xarray as xr
from gents.hfcollection import HFCollection, find_files, sort_hf_groups
from gents.timeseries import TSCollection

from cmip7_prep.include_patterns import (
    all_include_patterns,
    frequencies_for_realm,
    load_include_patterns,
)
from cmip7_prep.time_windows import (
    YEARS_NEEDED,
    is_stamped_at_end,
    needs_years,
    stamp_years,
)

MODELS = ["cesm", "noresm"]

# Realms come from the include-pattern tables rather than a list kept here, so
# a realm added to a table is immediately runnable.
DECLARED_REALMS = sorted(
    {realm for model in MODELS for realm in load_include_patterns(model)}
)

# ++++++++++++++++++++++++++++++
# Unusable history file detection
# ++++++++++++++++++++++++++++++


def time_record_count(path):
    """
    Returns the number of time records in a history file: 0 if it holds none,
    None if it has no time dimension, or -1 if it will not open.

    No decoding: only the length of the time dimension is needed, and decoding
    a broken time coordinate would fail on the very files this is looking for.
    engine="netcdf4": naming it skips xarray's backend search, which imports
    every installed plugin.
    """
    try:
        with xr.open_dataset(
            path, engine="netcdf4", decode_times=False, decode_cf=False
        ) as ds:
            return ds.sizes.get("time")
    except (OSError, ValueError):
        return -1


def _time_record_counts(paths, workers):
    """Return each path's time record count, in order.

    A pool is only started when there is more than one worker and more than one
    file to look at: asking for one worker should not cost a pool, and some
    environments refuse to create one at all.
    """
    if workers > 1 and len(paths) > 1:
        with ProcessPoolExecutor(
            max_workers=min(workers, len(paths)), initializer=die_with_parent
        ) as executor:
            return list(executor.map(time_record_count, paths))
    return [time_record_count(path) for path in paths]


def _overwrite_or_resume(ts_collection, overwrite, logger):
    """Return the collection set either to overwrite output or to resume.

    Asked to overwrite, GenTS rewrites every time series.  Otherwise the
    collection is narrowed to the timesteps no output covers yet, so a rerun
    after an interrupted run continues instead of repeating work.
    """
    if overwrite:
        logger.info("Overwriting any existing time series")
        return ts_collection.apply_overwrite("*")
    resumed = ts_collection.skip_existing()
    logger.info(
        "Skipping time series that already exist; pass --overwrite_timeseries "
        "to rewrite them"
    )
    return resumed


def variables_the_realm_needs(model, realm, logger, tables_root, cmip_vars=None):
    """Return the native variables this realm's CMORization will read.

    Without this, every realm reading the same history files generates a time
    series for every variable in them.  The three atmosphere realms all read
    cam.h0a and cam.h1a, so each produced the same ~170 files: atmosChem spent
    38 minutes on a 10-year case to use ten of them.

    The list comes from the realm's mapping, through the same function the
    pipeline uses to decide what to open, so it includes what a formula needs
    and the inputs vertical interpolation adds (PS, hyam, hybm, P0) rather than
    only the variables named directly.

    The CMOR table is what says a variable is on model levels, through its
    'alevel' dimension, so tables_root has to be set for PS to be collected.

    Returns None if the realm has no mapping, which leaves every variable to be
    generated -- the old behaviour, and the safe direction to fail in.
    """
    filename = f"{model}_to_cmip7_{realm}.yaml"
    try:
        mapping = Mapping.from_packaged_default(filename)
    except (FileNotFoundError, OSError, ValueError) as exc:
        logger.warning(
            "No usable mapping at %s (%s); generating every variable in the "
            "history files",
            filename,
            exc,
        )
        return None
    mapping.tables_root = Path(tables_root)
    mapping.realm = realm
    names = mapping.iter_variable_names()
    if cmip_vars is not None:
        names = [name for name in names if name in set(cmip_vars)]
    needed = sorted(_collect_required_model_vars(mapping, names))
    logger.info("%s needs %d native variable(s) from %s", realm, len(needed), filename)
    return needed


def _execute_or_report_complete(ts_collection, logger, workers=1, budget_gb=16.0):
    """Generate the time series, or report that there is nothing left to do.

    Narrowing a finished run to its missing timesteps leaves nothing, and GenTS
    treats an empty collection as an error.  Having already produced everything
    asked for is a success, so it is reported as one.

    GenTS groups variables that come from the same history files into one task
    and then splits each group into batches, 200 variables per batch by
    default.  A realm's variables all come from the same files, so they end up
    in a single batch, which is a single task, which goes to a single worker --
    leaving the rest idle however many were asked for.

    The batch size is set here to give several tasks per worker rather than
    one each.  One each sounds right but leaves no slack: the variables are
    wildly uneven -- a 3-D field is some fifty times the size of a 2-D one --
    so a worker that draws only small variables finishes in a minute and then
    has nothing to pick up, while another writes 3-D fields for eight.  With
    more tasks than workers the work redistributes as they free up.

    Batching still earns its place: a worker opens the history files once and
    writes every variable in its batch from them, so the batches are not made
    smaller than they need to be.
    """
    if len(ts_collection) == 0:
        logger.info("Every requested time series already exists; nothing to generate")
        return
    # Four tasks per worker: enough slack to even out the uneven variables
    # without re-reading the history files any more than necessary.
    tasks_wanted = max(1, workers) * 4
    batch_size = max(1, len(ts_collection) // tasks_wanted)
    logger.info(
        "Generating %d time series as ~%d task(s) of %d across %d worker(s)",
        len(ts_collection),
        max(1, len(ts_collection) // batch_size),
        batch_size,
        workers,
    )
    # GenTS gives every worker the same cache ceiling however many there are,
    # so its total grows with the worker count and a run that works at four
    # workers is killed at twelve.  Dividing a fixed budget keeps the total
    # flat and makes the worker count safe to raise.
    per_worker = max(1, int(budget_gb * 1024**3 / max(1, workers)))
    logger.info(
        "Cache ceiling %.2f GB per worker (%.1f GB across %d)",
        per_worker / 1024**3,
        budget_gb,
        workers,
    )
    if per_worker < 1024**3:
        logger.warning(
            "That is under 1 GB each, which means a lot of re-reading. Either "
            "use fewer workers or raise --memory-budget-gb, whichever the node "
            "can afford."
        )

    # raise_errors, because GenTS otherwise logs a failed order and carries
    # on.  A missing time series is never acceptable, since CMORization will
    # have no input for that variable, so the first failure stops the run.
    written = ts_collection.execute(
        optimize_batch_n=batch_size,
        memory_limit_bytes=per_worker,
        raise_errors=True,
    )
    # Checked as well, in case GenTS ever returns short without raising.
    asked = len(ts_collection)
    count = len(written) if written is not None else None
    if count is None:
        logger.warning(
            "GenTS reported nothing about what it wrote; %d time series were "
            "asked for and cannot be confirmed",
            asked,
        )
    elif count < asked:
        raise RuntimeError(
            f"GenTS wrote {count} of {asked} time series without raising. "
            f"The missing ones are a failure, not a skip."
        )
    else:
        logger.info("Wrote %d time series", count)


def timeseries_per_frequency(outputdir, model, realm, ice_sheet, frequencies):
    """Count the time series each requested frequency has in the output directory.

    A frequency is covered when any of its history streams produced output.
    NorESM land writes monthly output to both clm2.h0a and clm2.h0i, and only
    the first holds variables CMIP7 asks for.

    The patterns are the ones cmor_driver.py uses to find its input, so a
    frequency at zero is one CMORization would find nothing for.
    """
    counts = {}
    for frequency in frequencies:
        patterns = all_include_patterns(model, realm, ice_sheet, None, [frequency])
        counts[frequency] = sum(
            len(list(Path(outputdir).glob(f"*{pattern}*.nc"))) for pattern in patterns
        )
    return counts


def history_is_stamped_at_end(realm, paths):
    """Say whether a stream's history files stamp a record at the end of its period.

    The first file answers for the stream.  No decoding: only the names of the
    variables and the attributes of the time coordinate are needed.
    """
    if not paths:
        return False
    with xr.open_dataset(
        paths[0], engine="netcdf4", decode_times=False, decode_cf=False
    ) as ds:
        return is_stamped_at_end(realm, ds)


def find_unusable_files(inputdir, include_patterns, workers, logger):
    """Return the history files GenTS cannot derive a time step from.

    These are a file with no time records, a file that will not open, and every
    file of a group holding fewer than two time records between them.
    """
    candidates = sorted(
        {
            str(path)
            for pattern in include_patterns
            for path in find_files(inputdir, pattern)
        }
    )
    if not candidates:
        return []

    records = dict(zip(candidates, _time_record_counts(candidates, workers)))

    unusable = []
    for path, count in records.items():
        if count == 0:
            logger.warning("Skipping %s: zero time records", path)
            unusable.append(path)
        elif count == -1:
            logger.warning("Skipping %s: cannot be opened", path)
            unusable.append(path)

    usable = {path: count for path, count in records.items() if path not in unusable}
    for group, paths in sort_hf_groups([Path(path) for path in usable]).items():
        in_group = sum(usable[str(path)] for path in paths)
        if in_group < 2:
            logger.warning(
                "Skipping %d file(s) of %s: %d time record(s) between them, "
                "too few to measure a time step from. Files from another case "
                "in this directory group separately and look like this.",
                len(paths),
                group,
                in_group,
            )
            unusable.extend(str(path) for path in paths)

    if unusable:
        logger.warning(
            "Excluding %d of %d history file(s) from time series generation",
            len(unusable),
            len(candidates),
        )
    return unusable


# ++++++++++++++++++++++++++++++
# Input argument parser function
# ++++++++++++++++++++++++++++++


def parse_arguments():
    """
    Parses command-line input arguments using the argparse
    python module and outputs the final argument object.
    """

    parser = argparse.ArgumentParser(
        description="Utility to create time series for all time slice files in a directory"
    )

    required = parser.add_argument_group("required arguments")
    required.add_argument(
        "--inputdir",
        type=str,
        required=True,
        help="Full pathname of the directory containing the input history files",
    )
    required.add_argument(
        "--model",
        choices=MODELS,
        required=True,
        help=(
            "Model whose include patterns to use. The wrong one selects the "
            "wrong history streams, so there is no default."
        ),
    )
    required.add_argument(
        "--realm",
        choices=DECLARED_REALMS,
        required=True,
        help="Realm to process; sets the include patterns for the time series",
    )

    selection = parser.add_argument_group("selecting what to process")
    selection.add_argument(
        "--frequency",
        nargs="+",
        default=None,
        metavar="FREQ",
        help=(
            "Only generate time series for these frequencies, e.g. '--frequency "
            "6hr' or '--frequency mon day'. Frequencies are those defined for the "
            "realm in <model>_include_patterns.yaml. "
            "(Default: every frequency the realm defines.)"
        ),
    )
    selection.add_argument(
        "--sampling",
        choices=["tavg", "tpt"],
        default=None,
        help=(
            "Restrict to time-averaged ('tavg') or instantaneous ('tpt') history "
            "files. Default: collect both, since which is needed depends on the "
            "CMIP7 variable being produced later."
        ),
    )
    selection.add_argument(
        "--varlist",
        type=str,
        default=None,
        help=(
            "Comma separated list of variables to process. The default is the "
            "native variables the realm's mapping needs; see --all-variables "
            "to generate every variable in the history files instead."
        ),
    )
    selection.add_argument(
        "--cmip-vars",
        nargs="+",
        default=None,
        metavar="VARIABLE",
        help=(
            "Generate only the native source fields needed by these branded "
            "CMIP variable names"
        ),
    )
    selection.add_argument(
        "--all-variables",
        action="store_true",
        help=(
            "Generate a time series for every variable in the history files, "
            "not only the ones this realm needs. Slower, and produces the same "
            "output for every realm reading the same files."
        ),
    )
    selection.add_argument(
        "--tables-root",
        type=str,
        default=str(Path(_LOCAL_PATH).parent / "cmip7-cmor-tables"),
        help=(
            "CMIP7 CMOR tables checkout. A variable on model levels is read "
            "from the table's 'alevel' dimension, and surface pressure is "
            "collected for it. Pass the same checkout as cmor_driver.py."
        ),
    )
    selection.add_argument(
        "--ice-sheet",
        choices=["gris", "ais"],
        default=None,
        help=(
            "Ice sheet for the landIce realm: 'gris' (Greenland) or 'ais' "
            "(Antarctica). Required when --realm landIce; ignored otherwise."
        ),
    )
    selection.add_argument(
        "--years-spec",
        help="colon separated specification of years to process \n"
        " in format of year-first,year-last,year-increments \n "
        " where year-increments specifies how many years to user for each time series file \n"
        " (default: all files in inputdir are placed in one time series file)",
    )

    output = parser.add_argument_group("output")
    output.add_argument(
        "--outputdir",
        type=str,
        help="Full path to directory where output time series data will be placed "
        "(default: inputdir/../time_series)",
    )
    output.add_argument(
        "--overwrite_timeseries",
        action="store_true",
        help=(
            "Rewrite time series that already exist. Without this, existing "
            "output is kept and only the missing timesteps are produced, so "
            "an interrupted run can simply be repeated."
        ),
    )

    behaviour = parser.add_argument_group("how to run")
    behaviour.add_argument(
        "--workers",
        type=int,
        default=32,
        help="Number of workers (default: 32)",
    )
    behaviour.add_argument(
        "--memory-budget-gb",
        type=float,
        default=16.0,
        help=(
            "Total memory GenTS may use for caching across all workers "
            "(default: 16). Divided by --workers to give each one its "
            "ceiling, so raising the worker count does not raise total "
            "memory. GenTS on its own gives every worker 4 GB regardless of "
            "how many there are, which is what killed runs at 12 workers: "
            "48 GB of cache before any data is read."
        ),
    )
    behaviour.add_argument(
        "--debug", action="store_true", help="Turn on debug output (False by default)."
    )

    return parser.parse_args()


# ++++++++++++++++++++++++++++++
# main time series script
# ++++++++++++++++++++++++++++++


def main():

    # Parse command-line arguments
    args = parse_arguments()

    # Set up logging
    if args.debug:
        logging.basicConfig(
            level=logging.DEBUG,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
    else:
        logging.basicConfig(
            level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
        )
    logger = logging.getLogger("gen_timseries")

    if needs_years(args.realm) and not args.years_spec:
        logger.error("--years-spec is required for %s. %s", args.realm, YEARS_NEEDED)
        sys.exit(2)

    # For each file in list of files - regrid data
    debug = args.debug

    # Determine include patterns.  Patterns may contain a '{ice_sheet}'
    # placeholder (landIce), filled in from --ice-sheet at run time.
    try:
        patterns = all_include_patterns(
            args.model, args.realm, args.ice_sheet, args.sampling, args.frequency
        )
    except ValueError as exc:
        logger.error("%s", exc)
        sys.exit(1)
    include_patterns = [f"*{pattern}*" for pattern in patterns]
    if args.frequency:
        logger.info("Restricting to frequencies: %s", ", ".join(args.frequency))

    # Determine input directory
    inputdir = Path(args.inputdir)

    # Determine output directories
    if args.outputdir:
        outputdir = Path(args.outputdir)
    else:
        outputdir = inputdir / ".." / "time_series"

    # Determine parallelization
    workers = args.workers
    logger.info(f"Number of workers is {workers}")

    # Create time series by default
    logger.info(f"Timeseries generation starting for files in {inputdir}...")
    logger.info(f"  output will be placed in {outputdir}...")

    # Determine number of files used in time series creation
    cnt = 0
    filtered = []
    all_patterns = list(include_patterns)
    for include_pattern in include_patterns:
        num = len(find_files(inputdir, include_pattern))
        if num == 0:
            logger.info(
                "No files match %s; this stream was not written, skipping it",
                include_pattern,
            )
        else:
            cnt += num
            logger.info("Processing %d file(s) matching %s", num, include_pattern)
            filtered.append(include_pattern)
    include_patterns = filtered
    if cnt == 0:
        # Being asked to process a realm and finding nothing is a failure, not
        # a no-op: the caller named this realm, so an empty result means the
        # input directory, the realm or the frequencies were wrong.
        logger.error(
            "No input files in %s for realm %s with patterns %s",
            inputdir,
            args.realm,
            all_patterns,
        )
        sys.exit(1)
    logger.info(f"include patterns are {include_patterns}")

    if args.varlist:
        varlist = [v.strip() for v in args.varlist.split(",") if v.strip()]
    elif args.all_variables:
        varlist = None
    else:
        varlist = variables_the_realm_needs(
            args.model, args.realm, logger, args.tables_root, args.cmip_vars
        )
        if args.cmip_vars and not varlist:
            logger.error(
                "None of the requested CMIP variables are mapped for %s",
                args.realm,
            )
            sys.exit(1)

    # Drop files GenTS cannot read time bounds from before they reach it
    unusable_files = find_unusable_files(inputdir, include_patterns, workers, logger)

    # Determine how time series will be created
    if not args.years_spec:

        # Create base HFCollection
        logger.info("Starting hf_collection")
        hf_collection = HFCollection(inputdir, num_processes=workers)
        hf_collection = hf_collection.include(include_patterns)
        if unusable_files:
            hf_collection = hf_collection.exclude(unusable_files)
        logger.info("Finished hf_collection")

        # Create base TSCollection
        logger.info("Starting ts_collection")
        ts_collection = TSCollection(hf_collection, outputdir, num_processes=workers)
        if varlist:
            ts_collection = ts_collection.include("*", var_glob=varlist)
        # Empty here means nothing matched at all, which is a mistake worth
        # stopping for.  Empty only after narrowing below means the work was
        # already done, which is not.
        if len(ts_collection) == 0:
            raise RuntimeError(
                "No matching variables/files found for time series generation"
            )
        ts_collection = _overwrite_or_resume(
            ts_collection, args.overwrite_timeseries, logger
        )
        _execute_or_report_complete(
            ts_collection, logger, workers, args.memory_budget_gb
        )
        logger.info("Finished ts_collection")

    else:

        years = args.years_spec.split(":")
        year_first = int(years[0])
        year_last = int(years[1])
        nyears = int(years[2])
        logger.info("First year to use is %s", year_first)
        logger.info("Last year to use is %s", year_last)
        logger.info("Year increment for time series generation is %s", nyears)

        hf_collection = HFCollection(inputdir, num_processes=workers)
        if unusable_files:
            hf_collection = hf_collection.exclude(unusable_files)
        for include_pattern in include_patterns:
            logger.info("Processing files with pattern: %s", include_pattern)

            # CISM stamps a year's record on 1 January of the next year, so
            # the years asked for are held by the stamps of one year later.
            # cmor_driver.py places the times the same way.
            usable = [
                path
                for path in find_files(inputdir, include_pattern)
                if str(path) not in unusable_files
            ]
            stamped_at_end = history_is_stamped_at_end(args.realm, usable)
            if stamped_at_end:
                logger.info(
                    "%s stamps a record at the end of its year; a year is taken "
                    "from the stamp of the next year",
                    include_pattern,
                )

            for year in range(year_first, year_last + 1, nyears):
                first_stamp, last_stamp = stamp_years(
                    year, year + nyears - 1, stamped_at_end
                )
                hfp_collection = hf_collection.include([include_pattern])
                hfp_collection = hfp_collection.include_years(first_stamp, last_stamp)

                history_files = list(hfp_collection)
                logger.info(
                    "%s years %d-%d: %d history file(s)",
                    include_pattern,
                    year,
                    year + nyears - 1,
                    len(history_files),
                )
                for item in history_files:
                    logger.debug("%s", item)

                # Reads metadata from all files matching this pattern
                # Gets variable names, dimensions, time information, etc.
                hfp_collection.pull_metadata()

                # Set up the time series generation for this pattern's files
                ts_collection = TSCollection(
                    hfp_collection, outputdir, ts_orders=None, num_processes=workers
                )

                # Perform the time series generation for this pattern
                if varlist:
                    ts_collection = ts_collection.include("*", var_glob=varlist)
                if len(ts_collection) == 0:
                    # This history stream contains none of the variables
                    # this realm needs, so there is nothing to generate from
                    # it.  The remaining streams still have to be generated,
                    # so skip this one and carry on.
                    logger.warning(
                        "Nothing to generate from %s; skipping this stream",
                        include_pattern,
                    )
                    continue

                ts_collection = _overwrite_or_resume(
                    ts_collection, args.overwrite_timeseries, logger
                )
                if len(ts_collection):
                    logger.info(
                        "Variables scheduled: %s",
                        [order["primary_var"] for order in ts_collection],
                    )

                _execute_or_report_complete(
                    ts_collection, logger, workers, args.memory_budget_gb
                )
                logger.debug("Timeseries processing complete")

    # The last thing in the log, so the end of the file says what this step
    # produced without reading the rest of it.
    requested = args.frequency or frequencies_for_realm(args.model, args.realm)
    counts = timeseries_per_frequency(
        outputdir, args.model, args.realm, args.ice_sheet, requested
    )
    logger.info("Time series in %s for realm %s:", outputdir, args.realm)
    for frequency, count in counts.items():
        logger.info(
            "  %-4s %6d file(s)%s", frequency, count, "" if count else "  <-- none"
        )

    # A frequency with no output is a warning rather than a failure: the case
    # either wrote no history files at that frequency or wrote none holding the
    # variables this realm needs, and neither is something this run can fix.
    # run_reference_case.py reads the exit code, says so in its summary, and
    # carries on with the next realm.
    empty = [frequency for frequency, count in counts.items() if not count]
    if empty:
        logger.warning(
            "No time series for realm %s at %s frequency. The case wrote no "
            "history files at %s frequency, or none holding the variables %s "
            "needs. Nothing after this step can use that frequency.",
            args.realm,
            ", ".join(empty),
            ", ".join(empty),
            args.realm,
        )
        sys.exit(A_FREQUENCY_IS_EMPTY)


if __name__ == "__main__":
    main()
