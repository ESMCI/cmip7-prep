#!/usr/bin/env python3

"""Run the whole chain over one archived case, for every realm, in one command.

    python scripts/run_reference_case.py --case-dir <archive> --outdir <where>

For each realm the model declares, this runs gen_timeseries.py, then the fx
stage (cmor_driver.py --frequency fx, which writes the time-invariant fields
straight from the first history file and skips any already in the output
tree), then cmor_driver.py and validate_cmor_output.py for each of that realm's
frequencies, and prints one table at the end saying what succeeded, what
failed, and how much was produced.

Steps that succeed are recorded in the output directory, so repeating the
command after an interruption continues rather than starting over; --force
runs everything again.

Each step's result, time, workers and command also go into a run report beside
the validation reports, which index.html shows on its Run tab.

It is meant to be run on the machine holding the data, interactively -- there
is no batch submission here.  A full run takes a while, so start it under
``tmux`` or ``screen`` if the connection might drop.  Use ``--dry-run`` first to
see exactly which commands would be issued.

Validation is what decides whether a run was good: validate_cmor_output.py is
invoked with --strict, so a missing variable or a CMOR log error fails the run.
"""

import argparse
import csv
import json
import logging
import datetime
import shlex
import subprocess
import sys
import time
from pathlib import Path

_LOCAL_PATH = Path(__file__).resolve().parent
# sys.path.insert(0, str(_LOCAL_PATH.parent / "src"))

# pylint: disable=wrong-import-position
from cmip7_prep.time_windows import year_windows
from cmip7_prep.step_exit import (
    A_FREQUENCY_IS_EMPTY,
    NOTHING_TO_WRITE,
    RAN_AND_FOUND_PROBLEMS,
    RAN_AND_PASSED,
)
from cmip7_prep.data_version import checked_data_version
from cmip7_prep.cv_lookup import validate as validate_cv
from cmip7_prep.grids import MODEL_RESOLUTIONS
from cmip7_prep.reference_run import (
    CMOR_WORKERS,
    DATA_VERSION_RECORD,
    PLOT_WORKERS,
    STAGES,
    Plan,
    Step,
    build_plan,
    realms_for,
    record_data_version,
    source_id_for_resolution,
)
from cmip7_prep.build_validation_html import build_site

logger = logging.getLogger("run_reference_case")


def parse_arguments():
    """Parse and return the command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Run time series generation, CMORization and validation over one "
            "archived case, for every realm, and report the result."
        )
    )

    # Grouped so --help states plainly which arguments must be given.  All five
    # describe the case itself: a wrong value produces output that looks valid,
    # so none of them may be defaulted.
    required = parser.add_argument_group("required arguments")
    required.add_argument(
        "--case-dir",
        required=True,
        help="Archived case root, holding atm/, lnd/, ice/, glc/ and ocn/",
    )
    required.add_argument(
        "--outdir",
        required=True,
        help="Directory to write timeseries/ and cmor/ output into",
    )
    required.add_argument(
        "--model",
        choices=["noresm", "cesm"],
        required=True,
        help=(
            "Model whose include patterns and variable mappings to use. "
            "The wrong one produces plausible but wrong output."
        ),
    )
    required.add_argument(
        "--model-res",
        choices=list(MODEL_RESOLUTIONS),
        required=True,
        help=(
            "Model resolution, as named in data/<model>_grids.yaml. It selects "
            "the grid each realm's input is on and the grid label its output "
            "carries, so every realm needs it."
        ),
    )
    required.add_argument(
        "--experiment",
        required=True,
        help=(
            "CMIP7 experiment_id of the case, e.g. piControl. Checked against "
            "the controlled vocabulary before any work starts."
        ),
    )
    required.add_argument(
        "--data-version",
        required=True,
        metavar="vYYYYMMDD",
        help=(
            "Edition of the dataset this output belongs to, as the date "
            "vYYYYMMDD. It is the <version> directory the DRS path ends "
            "in. Separate "
            "runs covering different years of one case need the same value, "
            "because the DRS keeps every time range of a variable in one "
            "version directory."
        ),
    )

    selection = parser.add_argument_group("selecting what to run")
    selection.add_argument(
        "--realms",
        nargs="+",
        default=None,
        metavar="REALM",
        help="Realms to process (default: every realm the model declares)",
    )
    selection.add_argument(
        "--frequencies",
        nargs="+",
        default=None,
        metavar="FREQ",
        help="Frequencies to process (default: every frequency each realm declares)",
    )
    selection.add_argument(
        "--variables",
        nargs="+",
        default=None,
        metavar="VARIABLE",
        help=(
            "Only generate, CMORize and validate these branded CMIP7 variable "
            "names. The selection is applied per realm and frequency."
        ),
    )
    selection.add_argument(
        "--missing-only",
        action="store_true",
        help=(
            "Read missing_variables.csv from prior validation reports in the "
            "output tree with the same ensemble scope and rerun only those "
            "branded variables; when validation is selected, refresh the full "
            "reports for affected scopes"
        ),
    )
    selection.add_argument(
        "--enforce-diag-pack",
        dest="enforce_diag_pack",
        nargs="+",
        choices=["aerocom", "cosp"],
        default=[],
        help=(
            "For NorESM, force one or both diagnostic packages on for every "
            "validation step. Without this option, AeroCom and COSP are "
            "inferred independently from GenTS time-series files."
        ),
    )
    selection.add_argument(
        "--years",
        default=None,
        help=(
            "Years to process, as gen_timeseries.py's --years-spec: "
            "first:last:increment, e.g. 1526:1527:2 for two years in one file"
        ),
    )
    selection.add_argument(
        "--stages",
        nargs="+",
        choices=list(STAGES),
        default=list(STAGES),
        help="Stages to run (default: all four)",
    )
    selection.add_argument(
        "--variant-label",
        default=None,
        metavar="rXiYpZfW",
        help=(
            "Ensemble member to label the output with, e.g. r1i1p1f1 "
            "(cmor_driver.py's --realization-initialization-physics-forcing). "
            "Needed when producing output for submission rather than just "
            "exercising the chain, since it distinguishes members."
        ),
    )
    selection.add_argument(
        "--ice-sheet",
        choices=["gris", "ais"],
        default=None,
        help="Ice sheet for the landIce realm (default: gris)",
    )

    selection.add_argument(
        "--data-version-note",
        default=None,
        metavar="TEXT",
        help=(
            "What this data version is for, e.g. 'starting the cmorization'. "
            "Recorded with the version and the date in data_versions.md in "
            "the CMOR root, which is what says why one edition replaced "
            "another. A version already recorded there keeps its note."
        ),
    )

    reporting = parser.add_argument_group("what to report")
    reporting.add_argument(
        "--plots",
        action="store_true",
        help=(
            "Have validation plot each variable: a mean time series, and a "
            "time-mean map where the data are on a plottable grid"
        ),
    )
    reporting.add_argument(
        "--html",
        action="store_true",
        help=(
            "Have validation rebuild its static HTML index, so the reports "
            "and plots for every realm can be browsed in one place. The index "
            "also shows this run: each step's result, time and workers, and "
            "the command it was started with"
        ),
    )
    reporting.add_argument(
        "--max-plots",
        type=int,
        default=None,
        metavar="N",
        help="Plot at most N variables per plot type (default: no limit)",
    )
    reporting.add_argument(
        "--plot-years",
        default=None,
        metavar="FIRST:LAST",
        help=(
            "With --plots, plot only these years, for example 296:300. A plot "
            "then reads those years and not every year in the output, which "
            "is what makes plotting a long run slow (default: every year)"
        ),
    )

    behaviour = parser.add_argument_group("how to run")
    behaviour.add_argument(
        "--ts-workers",
        type=int,
        default=4,
        help=(
            "Worker processes for time series generation (default: 4, chosen "
            "to be polite on a shared interactive node). See --cmor-workers "
            "for the other stage."
        ),
    )
    behaviour.add_argument(
        "--cmor-workers",
        type=int,
        default=CMOR_WORKERS,
        help=(
            f"Worker processes for CMORization (default: {CMOR_WORKERS}). "
            "Counted separately from --ts-workers because a CMOR worker "
            "holds one variable's regridded arrays for the window being "
            "written, around 350 MB for a ten-year window. Cores rather than "
            "memory usually limit how many are useful."
        ),
    )
    behaviour.add_argument(
        "--plot-workers",
        type=int,
        default=PLOT_WORKERS,
        help=(
            f"Worker processes for --plots (default: {PLOT_WORKERS}). Each "
            "draws the plots of one variable at a time. The validation log "
            "gives the peak memory of the largest one."
        ),
    )
    behaviour.add_argument(
        "--force",
        action="store_true",
        help=(
            "Run every step again, including those a previous run in this "
            "output directory already completed, and rewrite time series "
            "that already exist"
        ),
    )
    behaviour.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the commands that would run, and exit",
    )
    behaviour.add_argument(
        "--stop-on-failure",
        action="store_false",
        dest="keep_going",
        default=True,
        help=(
            "Stop after a failing time series or CMORization step instead "
            "of keeping on going. Validation failures never stop a run whether this is "
            "given or not: validation reports rather than produces, and under "
            "--strict it fails while any requested variable is missing."
        ),
    )
    behaviour.add_argument(
        "--tables-root",
        default=None,
        help=(
            "cmip7-cmor-tables checkout. Used to check --experiment against "
            "the controlled vocabulary before starting, and passed on to "
            "CMORization (default: the one beside this repo)"
        ),
    )
    behaviour.add_argument("--log-level", default="INFO", help="Default: INFO")
    return parser.parse_args()


# Steps that finished are recorded here so a repeated run continues instead of
# starting over.  One file per output directory, next to the logs.
COMPLETED_NAME = "completed_steps.json"


def period_tag(years: str | None) -> str | None:
    """Return a name for the period a run covers, or None without --years.

    ``"1:50:10"`` gives ``"1-50"``. Each period gets its own step logs and its
    own record of what finished, so one period cannot overwrite another's. The
    output tree and the time series stay shared, because years 1-50 and 51-100
    are one dataset.
    """
    if not years:
        return None
    windows = year_windows(years)
    return f"{windows[0][0]}-{windows[-1][1]}"


def completed_path(outdir: Path, tag: str | None) -> Path:
    """Return the path of a run's record of finished steps."""
    if tag is None:
        return outdir / COMPLETED_NAME
    return outdir / f"completed_steps_{tag}.json"


def step_log_dir(outdir: Path, tag: str | None) -> Path:
    """Return the directory a run's per-step logs go in. run.log sits above it."""
    if tag is None:
        return outdir / "logs"
    return outdir / "logs" / tag


# Some steps end with an exit code that is neither success nor failure. This
# table gives the label each such ending gets in the summary. The run records
# the step and carries on. A step with nothing to write did all there was to
# do, so it reads as ok.
NOTED_OUTCOMES = {
    ("validate", RAN_AND_FOUND_PROBLEMS): "reported problems",
    ("timeseries", A_FREQUENCY_IS_EMPTY): "warning",
    ("cmor", NOTHING_TO_WRITE): "ok",
    ("fx", NOTHING_TO_WRITE): "ok",
}

# The remark that follows the label of such a step in the log and the summary.
OUTCOME_REMARKS = {
    ("cmor", NOTHING_TO_WRITE): "nothing to write",
    ("fx", NOTHING_TO_WRITE): "nothing to write",
}


def step_label(step: Step) -> str:
    """Return how a step reads in the list of what a run is about to do.

    A time series step covers every frequency of its realm at once and carries
    no single frequency, so it is named by its realm alone.
    """
    return f"{step.realm} {step.frequency}" if step.frequency else step.realm


def outcome_label(stage: str, returncode: int) -> str:
    """Return how a finished step's result reads in the summary."""
    if returncode == 0:
        return "ok"
    return NOTED_OUTCOMES.get((stage, returncode), f"FAILED ({returncode})")


def counts_as_done(stage: str, returncode: int) -> bool:
    """Return True when a resume can skip this step.

    A step counts if it succeeded, or if it ended in one of the noted outcomes.

    --force skips nothing.
    """
    if returncode == RAN_AND_PASSED:
        return True
    return (stage, returncode) in NOTED_OUTCOMES


def should_stop(stage: str, returncode: int, keep_going: bool) -> bool:
    """Return True when a finished step's result should stop the rest of the run.

    Validation never stops a run. It reports rather than produces, and under
    --strict it fails whenever a requested variable is missing.

    A noted outcome never stops a run either. It says the case has nothing to
    give rather than that something is wrong.

    Nor does the fx stage: the time-dependent steps after it read the time
    series, not anything it writes, so its failure is reported and no more.

    If other failure stops the run if keep_going is false. Everything after it
    would read input that is not there.
    """
    if returncode == 0 or stage in ("validate", "fx"):
        return False
    if (stage, returncode) in NOTED_OUTCOMES:
        return False
    return not keep_going


def read_completed(path: Path) -> set[str]:
    """Return the keys of steps a previous run of this period completed."""
    if not path.is_file():
        return set()
    try:
        return set(json.loads(path.read_text(encoding="utf-8")))
    except (ValueError, OSError) as exc:
        logger.warning("Ignoring %s: %s", path, exc)
        return set()


def record_completed(path: Path, done: set[str]) -> None:
    """Write the set of completed step keys, sorted so the file diffs cleanly."""
    try:
        path.write_text(json.dumps(sorted(done), indent=2) + "\n", encoding="utf-8")
    except OSError as exc:
        logger.warning("Could not record progress in %s: %s", path, exc)


def missing_variables_from_reports(
    cmor_root: Path,
    model: str,
    source_id: str,
    experiment: str,
    realms: list[str] | None = None,
    frequencies: list[str] | None = None,
    variant_label: str | None = None,
) -> dict[str, list[str]]:
    """Return missing variables from reports matching the requested ensemble."""
    wanted_realms = set(realms or realms_for(model))
    missing: dict[str, list[str]] = {}
    found_reports = 0
    report_root = cmor_root / "validation_reports"
    for realm in sorted(wanted_realms):
        for report in sorted(
            report_root.glob(f"{model}_{source_id}_{realm}_{experiment}_*")
        ):
            frequency = report.name.rsplit("_", 1)[-1]
            if frequencies and frequency not in frequencies:
                continue
            path = report / "missing_variables.csv"
            if not path.is_file():
                continue
            summary_path = report / "validation_summary.json"
            try:
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise ValueError(
                    f"Cannot determine ensemble scope from {summary_path}: {exc}. "
                    "Rerun full validation for the requested ensemble."
                ) from exc
            scope = summary.get("scope") if isinstance(summary, dict) else None
            if (
                not isinstance(scope, dict)
                or "ensemble_member" not in scope
                or (
                    scope["ensemble_member"] is not None
                    and not isinstance(scope["ensemble_member"], str)
                )
            ):
                raise ValueError(
                    f"Missing or invalid ensemble scope in {summary_path}. "
                    "Rerun full validation for the requested ensemble."
                )
            if scope["ensemble_member"] != variant_label:
                raise ValueError(
                    f"Ensemble scope mismatch in {summary_path}: "
                    f"report has {scope['ensemble_member']!r}, requested "
                    f"{variant_label!r} (None means all members). "
                    "Rerun full validation for the requested ensemble."
                )
            found_reports += 1
            with path.open(newline="", encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    if row.get("variable"):
                        missing.setdefault(frequency, [])
                        if row["variable"] not in missing[frequency]:
                            missing[frequency].append(row["variable"])
    if not found_reports:
        scope = f"{cmor_root}/validation_reports"
        raise ValueError(f"No validation reports with missing-variable CSVs in {scope}")
    return {frequency: sorted(names) for frequency, names in sorted(missing.items())}


# The run report is written beside the validation reports, in the directory
# index.html is built from.  Each period has its own, like its record of
# finished steps.
REPORTS_DIR = "validation_reports"
RUN_REPORT_NAME = "run_report.json"

# What each noted outcome means.  The run report carries it, because a reader
# of index.html may not be able to open the step log.
OUTCOME_NOTES = {
    ("validate", RAN_AND_FOUND_PROBLEMS): (
        "Validation ran and listed problems with the output."
    ),
    ("timeseries", A_FREQUENCY_IS_EMPTY): (
        "A frequency has no time series. The case wrote no history files "
        "holding the variables this realm needs at that frequency."
    ),
    ("cmor", NOTHING_TO_WRITE): "No mapped variable at this frequency.",
    ("fx", NOTHING_TO_WRITE): "No mapped time-invariant variable.",
}

# How many lines of a failed step's log the run report keeps.
LOG_TAIL_LINES = 20


def run_report_path(cmor_root: Path, tag: str | None) -> Path:
    """Return the path of a period's run report."""
    name = RUN_REPORT_NAME if tag is None else f"run_report_{tag}.json"
    return Path(cmor_root) / REPORTS_DIR / name


def read_run_report(path: Path) -> dict:
    """Return a period's run report, or an empty one when there is none yet."""
    if not path.is_file():
        return {}
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        logger.warning("Ignoring %s: %s", path, exc)
        return {}
    return report if isinstance(report, dict) else {}


def record_run_report(path: Path, report: dict) -> None:
    """Write a period's run report."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    except OSError as exc:
        logger.warning("Could not write the run report %s: %s", path, exc)


def now() -> str:
    """Return the local time to the second, as the run report records it."""
    return datetime.datetime.now().isoformat(timespec="seconds")


def start_run_report(
    path: Path, args: argparse.Namespace, tag: str | None, skipped: list[str]
) -> dict:
    """Return the period's run report with this invocation added to it.

    A repeated run of a period keeps the steps of the earlier runs, so the
    report holds the latest result of every step.
    """
    report = read_run_report(path)
    report.update(
        {
            "period": tag,
            "case": Path(args.case_dir).name,
            "case_dir": str(args.case_dir),
            "outdir": str(args.outdir),
            "model": args.model,
            "model_res": args.model_res,
            "experiment": args.experiment,
            "data_version": args.data_version,
            "variant_label": args.variant_label,
            "ts_workers": args.ts_workers,
            "cmor_workers": args.cmor_workers,
            "skipped": list(skipped),
        }
    )
    report.setdefault("steps", [])
    report.setdefault("invocations", []).append(
        {"started": now(), "finished": None, "command": shlex.join(sys.argv)}
    )
    return report


def add_step_to_report(report: dict, outcome: dict) -> None:
    """Put one step's result in the report, in place of any earlier result."""
    steps = report.setdefault("steps", [])
    for index, step in enumerate(steps):
        if step["key"] == outcome["key"]:
            steps[index] = outcome
            return
    steps.append(outcome)


def log_tail(log_path: Path, lines: int = LOG_TAIL_LINES) -> list[str]:
    """Return the last lines of a step log."""
    try:
        text = Path(log_path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    return text.splitlines()[-lines:]


def rebuild_index(cmor_root: Path) -> None:
    """Rebuild index.html so that it shows the whole run.

    The last validation step builds the page before its own result is in the
    run report.
    """
    try:
        index = build_site(Path(cmor_root) / REPORTS_DIR)
    except OSError as exc:
        logger.warning("Could not rebuild the validation index: %s", exc)
        return
    logger.info("The run report and the validation reports are in %s.", index)


def run_step(step: Step, log_dir: Path) -> dict:
    """Run one step, tee its output to a log file, and return the outcome."""
    log_path = log_dir / step.log_name
    logger.info("[%s] %s", step.key, " ".join(step.command))
    started_at = now()
    started = time.time()
    with open(log_path, "w", encoding="utf-8") as log_file:
        log_file.write(" ".join(step.command) + "\n\n")
        log_file.flush()
        completed = subprocess.run(
            step.command,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            check=False,
        )
    elapsed = time.time() - started
    label = outcome_label(step.stage, completed.returncode)
    outcome = {
        "key": step.key,
        "stage": step.stage,
        "realm": step.realm,
        "frequency": step.frequency,
        "returncode": completed.returncode,
        "outcome": label,
        "seconds": elapsed,
        "workers": step.workers or 1,
        "started": started_at,
        "finished": now(),
        "command": shlex.join(step.command),
        "log": str(log_path),
    }
    note = OUTCOME_NOTES.get((step.stage, completed.returncode))
    if note:
        outcome["note"] = note
    if label.startswith("FAILED"):
        outcome["log_tail"] = log_tail(log_path)
    if label == "ok":
        remark = OUTCOME_REMARKS.get((step.stage, completed.returncode))
        logger.info(
            "[%s] ok in %.1fs%s", step.key, elapsed, f", {remark}" if remark else ""
        )
    elif label != "ok" and not label.startswith("FAILED"):
        # Neither success nor failure: a validation report, or a time series
        # step warning that a frequency has no output.  The log says which.
        logger.warning(
            "[%s] %s after %.1fs -- see %s",
            step.key,
            label,
            elapsed,
            log_path,
        )
    else:
        logger.error(
            "[%s] FAILED (exit %d) after %.1fs -- see %s",
            step.key,
            completed.returncode,
            elapsed,
            log_path,
        )
    return outcome


# Opened by _start_run_log once the output directory is known.  The plan and
# the summary table are printed rather than logged, so they need routing to the
# file explicitly; everything that goes through a logger is handled by the
# file handler instead.
_RUN_LOG = None
RUN_LOG_NAME = "run.log"


def _start_run_log(log_dir: Path):
    """Send the logger and everything printed to <log_dir>/run.log as well.

    A run is hours long and its own account of itself -- which steps ran, how
    long each took, which failed -- existed only in the terminal, so it was
    lost to a closed window or a dropped connection.  The per-step logs were
    kept, but the timings and the summary were not.

    Appended to, never truncated.  Re-running one realm into a finished run's
    directory is the ordinary way to repair it, and that must not erase the
    timings of the run being repaired.  Each run writes a banner first so the
    file reads as a sequence of runs.
    """
    global _RUN_LOG  # pylint: disable=global-statement
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / RUN_LOG_NAME
    handler = logging.FileHandler(path, mode="a", encoding="utf-8")
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    logging.getLogger().addHandler(handler)
    _RUN_LOG = open(path, "a", encoding="utf-8")  # pylint: disable=consider-using-with
    started = datetime.datetime.now().isoformat(timespec="seconds")
    _RUN_LOG.write(f"\n{'=' * 78}\nRUN STARTED {started}\n{'=' * 78}\n")
    _RUN_LOG.flush()
    return path


def say(text: str = "") -> None:
    """Print to the terminal, and to the run log if one is open."""
    print(text)
    if _RUN_LOG is not None:
        _RUN_LOG.write(text + "\n")
        _RUN_LOG.flush()


def print_plan(plan: Plan) -> None:
    """Print the commands a run would issue, in the order it would issue them.

    Grouped by realm, because that is how a run proceeds: one realm's time
    series, CMORization and validation complete before the next realm starts.
    """
    realm = None
    for step in plan.steps:
        if step.realm != realm:
            realm = step.realm
            count = sum(1 for s in plan.steps if s.realm == realm)
            say(f"\n=== {realm} ({count} step(s)) ===")
        say(f"  {step.key}")
        say(f"    {' '.join(step.command)}")
    say(f"\n{len(plan.steps)} step(s) in total")
    if plan.skipped:
        say("\n=== skipped ===")
        for reason in plan.skipped:
            say(f"  {reason}")


def print_report(outcomes: list[dict], plan: Plan) -> None:
    """Print the end-of-run summary table."""
    say("\n" + "=" * 78)
    say("REFERENCE CASE RUN")
    say("=" * 78)

    width = max((len(o["key"]) for o in outcomes), default=10)
    for outcome in outcomes:
        status = outcome_label(outcome["stage"], outcome["returncode"])
        remark = OUTCOME_REMARKS.get((outcome["stage"], outcome["returncode"]))
        if remark:
            status += f", {remark}"
        say(f"  {outcome['key']:<{width}}  {outcome['seconds']:9.1f}s  {status}")

    # Counted the way they are labelled: a validation report is not a failure.
    broken = [
        o
        for o in outcomes
        if outcome_label(o["stage"], o["returncode"]).startswith("FAILED")
    ]
    reported = [
        o
        for o in outcomes
        if outcome_label(o["stage"], o["returncode"]) == "reported problems"
    ]
    warned = [
        o for o in outcomes if outcome_label(o["stage"], o["returncode"]) == "warning"
    ]
    say("-" * 78)
    tally = f"  {len(outcomes) - len(broken) - len(reported) - len(warned)} ok"
    if reported:
        tally += f", {len(reported)} reported problems"
    if warned:
        tally += f", {len(warned)} with warnings"
    tally += f", {len(broken)} failed"
    total = sum(o["seconds"] for o in outcomes)
    say(f"{tally}, {total:.1f}s")

    # Where the time went, which is the question asked after every long run.
    by_stage: dict[str, float] = {}
    for outcome in outcomes:
        by_stage[outcome["stage"]] = (
            by_stage.get(outcome["stage"], 0.0) + outcome["seconds"]
        )
    if len(by_stage) > 1:
        spent = ", ".join(
            f"{stage} {seconds:.1f}s"
            for stage, seconds in sorted(by_stage.items(), key=lambda kv: -kv[1])
        )
        say(f"  by stage: {spent}")

    if plan.skipped:
        say("\n  skipped:")
        for reason in plan.skipped:
            say(f"    {reason}")

    if broken:
        say("\n  logs for the failures:")
        for outcome in broken:
            say(f"    {outcome['key']}: {outcome['log']}")
    if reported:
        say("\n  validation reports:")
        for outcome in reported:
            say(f"    {outcome['key']}: {outcome['log']}")
    if warned:
        say("\n  logs for the warnings:")
        for outcome in warned:
            say(f"    {outcome['key']}: {outcome['log']}")


def main():
    """Build the plan, run it, and report."""
    args = parse_arguments()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    run_log = _start_run_log(Path(args.outdir) / "logs")

    case_dir = Path(args.case_dir)
    if not case_dir.is_dir():
        logger.error("No such case directory: %s", case_dir)
        sys.exit(2)

    # Fail on a bad experiment now rather than after the time series stage: CMOR
    # would reject it at write time, by which point the slow part has run.
    tables_root = Path(args.tables_root or _LOCAL_PATH.parent / "cmip7-cmor-tables")
    try:
        validate_cv(tables_root, "experiment_id", args.experiment)
        checked_data_version(args.data_version)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        logger.error("%s", exc)
        sys.exit(2)
    if args.variables and args.missing_only:
        logger.error("--variables and --missing-only cannot be used together")
        sys.exit(2)

    variables = args.variables
    if args.missing_only:
        try:
            variables = missing_variables_from_reports(
                Path(args.outdir) / "cmor",
                args.model,
                source_id_for_resolution(args.model, args.model_res),
                args.experiment,
                args.realms,
                args.frequencies,
                args.variant_label,
            )
        except ValueError as exc:
            logger.error("%s", exc)
            sys.exit(2)
        if not variables:
            logger.info("The selected validation reports contain no missing variables")
            return

    diag_pack_kwargs = {}
    if args.enforce_diag_pack:
        diag_pack_kwargs["enforce_diag_packs"] = args.enforce_diag_pack

    try:
        plan = build_plan(
            case_dir=case_dir,
            outdir=args.outdir,
            model=args.model,
            realms=args.realms,
            frequencies=args.frequencies,
            years=args.years,
            stages=args.stages,
            model_res=args.model_res,
            experiment=args.experiment,
            data_version=args.data_version,
            ts_workers=args.ts_workers,
            cmor_workers=args.cmor_workers,
            ice_sheet=args.ice_sheet,
            overwrite_timeseries=args.force,
            plots=args.plots,
            html=args.html,
            max_plots=args.max_plots,
            plot_years=args.plot_years,
            plot_workers=args.plot_workers,
            variant_label=args.variant_label,
            tables_root=args.tables_root,
            variables=variables,
            refresh_full_validation=args.missing_only,
            scripts_dir=_LOCAL_PATH,
            **diag_pack_kwargs,
        )
    except ValueError as exc:
        logger.error("%s", exc)
        sys.exit(2)

    if not plan.steps:
        logger.error("Nothing to do. Skipped: %s", plan.skipped or "(nothing)")
        sys.exit(2)

    if args.dry_run:
        print_plan(plan)
        return

    if "cmor" in args.stages:
        added = record_data_version(
            plan.cmor_root, args.data_version, args.data_version_note
        )
        if added:
            logger.info(
                "Recorded %s in %s",
                args.data_version,
                Path(plan.cmor_root) / DATA_VERSION_RECORD,
            )

    outdir = Path(args.outdir)
    # Per-period, so finishing years 51-100 cannot overwrite the step logs or
    # the progress record of years 1-50.  run.log stays shared and appended to,
    # so one file still tells the whole story.
    tag = period_tag(args.years)
    log_dir = step_log_dir(outdir, tag)
    log_dir.mkdir(parents=True, exist_ok=True)
    completed_file = completed_path(outdir, tag)
    targeted = variables is not None
    completed = set() if targeted else read_completed(completed_file)
    if args.force and not targeted:
        # --force reruns the steps in this plan, so only their keys are
        # dropped.  Forcing one realm leaves the record of every other realm
        # intact, and a later run still skips those.
        completed -= {step.key for step in plan.steps}

    to_run = [step for step in plan.steps if step.key not in completed]
    done_already = len(plan.steps) - len(to_run)

    logger.info(
        "Running %s for %s of %s, over %s.",
        " and ".join(args.stages),
        f"years {tag}" if tag else "every year present",
        args.experiment,
        ", ".join(sorted({step.realm for step in plan.steps})),
    )
    # Named, not just counted: "12 steps" says nothing about which realm or
    # frequency is about to take an hour.  One line per stage keeps it short.
    for stage in args.stages:
        in_stage = [step for step in to_run if step.stage == stage]
        if in_stage:
            logger.info(
                "  %d %s step(s): %s",
                len(in_stage),
                stage,
                ", ".join(step_label(s) for s in in_stage),
            )
    if done_already:
        logger.info(
            "  %d step(s) were done by an earlier run and will be skipped. Add "
            "--force to do them again.",
            done_already,
        )

    logger.info("Each step's output goes to %s.", log_dir)
    logger.info("A record of every run of this period goes to %s.", run_log)

    report_file = run_report_path(plan.cmor_root, tag)
    report = start_run_report(report_file, args, tag, plan.skipped)

    outcomes = []
    for step in plan.steps:
        if step.key in completed:
            logger.info("[%s] already done, skipping", step.key)
            continue
        outcome = run_step(step, log_dir)
        outcomes.append(outcome)
        # Written after every step, so index.html can show a run in progress.
        add_step_to_report(report, outcome)
        record_run_report(report_file, report)

        if counts_as_done(step.stage, outcome["returncode"]):
            if not targeted:
                completed.add(step.key)
                # Written after every step, so an interrupted run still knows
                # what it finished. A targeted repair must not mark the full
                # realm/frequency step complete.
                record_completed(completed_file, completed)

        # Decided separately from recording.
        if should_stop(step.stage, outcome["returncode"], args.keep_going):
            logger.error(
                "Stopping here; don't pass --stop-on-failure to carry on past a failed %s step",
                step.stage,
            )
            break

    if not outcomes:
        logger.info("Nothing left to do: every planned step was already completed")
        return
    report["invocations"][-1]["finished"] = now()
    record_run_report(report_file, report)
    print_report(outcomes, plan)
    if args.html:
        rebuild_index(plan.cmor_root)

    # A validation report is not a failure of the run, so it does not decide
    # the exit code either -- otherwise every run exits non-zero for ever,
    # which makes the code useless for telling whether anything is wrong.
    broken = [
        outcome
        for outcome in outcomes
        if outcome_label(outcome["stage"], outcome["returncode"]).startswith("FAILED")
    ]
    sys.exit(1 if broken else 0)


if __name__ == "__main__":
    main()
