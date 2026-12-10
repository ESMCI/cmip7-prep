#!/usr/bin/env python3
"""Build the run reports of a finished run from its run.log.

run_reference_case.py writes a run report while it runs, and index.html shows
it in the Run tab. A run made by an earlier version has no run report, but its
logs/run.log holds the same facts. This script reads that file, writes one run
report for each period in it, and rebuilds index.html.

    python scripts/run_report_from_log.py --outdir <outdir>

run.log does not record the command a run was started with, so the report
leaves it out.
"""

from __future__ import annotations

import argparse
import logging
import re
import shlex
import sys
from pathlib import Path

from build_validation_html import build_site
from run_reference_case import (
    NOTED_OUTCOMES,
    NOTHING_TO_WRITE,
    OUTCOME_REMARKS,
    OUTCOME_NOTES,
    REPORTS_DIR,
    RUN_LOG_NAME,
    add_step_to_report,
    log_tail,
    outcome_label,
    record_run_report,
    run_report_path,
)

logger = logging.getLogger("run_report_from_log")

BANNER = re.compile(r"^RUN STARTED (\S+)$")
LOGGED = re.compile(
    r"^(\d{4}-\d\d-\d\d) (\d\d:\d\d:\d\d),\d+ \w+ run_reference_case: (.*)$"
)
RUNNING = re.compile(
    r"^Running .* for (years (\S+)|every year present) of (\S+), over "
)
LOG_DIR = re.compile(r"^Each step's output goes to (.+)\.$")
STEP = re.compile(r"^\[([^\]]+)\] (.*)$")
PASSED = re.compile(r"^ok in ([\d.]+)s(?:, (.+))?$")
FAILED = re.compile(r"^FAILED \(exit (-?\d+)\) after ([\d.]+)s -- see (.+)$")
NOTED = re.compile(r"^(.+) after ([\d.]+)s -- see (.+)$")
SKIPPED_HEADING = "  skipped:"


def option(argv: list[str], flag: str) -> str | None:
    """Return the value that follows a flag in a command, or None."""
    if flag in argv:
        index = argv.index(flag)
        if index + 1 < len(argv):
            return argv[index + 1]
    return None


def split_key(key: str) -> tuple[str, str, str | None]:
    """Return the stage, realm and frequency a step key names.

    The step that writes a realm's time-invariant variables has the key
    cmor-<realm>-fx and belongs to the fx stage.
    """
    parts = key.split("-", 2)
    stage = parts[0]
    realm = parts[1] if len(parts) > 1 else ""
    frequency = parts[2] if len(parts) > 2 else None
    if stage == "cmor" and frequency == "fx":
        stage = "fx"
    return stage, realm, frequency


def noted_returncode(stage: str, label: str) -> int | None:
    """Return the exit code that gives a stage this label, or None.

    A run.log may label a CMOR or fx step that had nothing to write as a
    warning.
    """
    if stage in ("cmor", "fx") and label == "warning":
        return NOTHING_TO_WRITE
    for (noted_stage, returncode), noted_label in NOTED_OUTCOMES.items():
        if noted_stage == stage and noted_label == label:
            return returncode
    return None


def remarked_returncode(stage: str, remark: str | None) -> int:
    """Return the exit code of a step logged as ok, with or without a remark."""
    for (noted_stage, returncode), noted_remark in OUTCOME_REMARKS.items():
        if noted_stage == stage and noted_remark == remark:
            return returncode
    return 0


def case_dir_of(argv: list[str]) -> str | None:
    """Return the case directory a step command names, or None.

    A CMOR command may carry it as --case-dir. A time series command reads
    <case_dir>/<component>/hist.
    """
    case_dir = option(argv, "--case-dir")
    if case_dir:
        return case_dir
    inputdir = option(argv, "--inputdir")
    if inputdir and Path(inputdir).name == "hist":
        return str(Path(inputdir).parent.parent)
    return None


def describe_from_command(report: dict, stage: str, argv: list[str]) -> None:
    """Fill in what a step command says about the whole run."""
    for name, flag in (
        ("model", "--model"),
        ("model_res", "--model-res"),
        ("data_version", "--data-version"),
        ("variant_label", "--variant-label"),
    ):
        value = option(argv, flag)
        if value:
            report[name] = value
    case_dir = case_dir_of(argv)
    if case_dir:
        report["case_dir"] = case_dir
        report["case"] = Path(case_dir).name
    workers = option(argv, "--workers")
    if workers and workers.isdigit():
        if stage == "timeseries":
            report["ts_workers"] = int(workers)
        elif stage in ("cmor", "fx"):
            report["cmor_workers"] = int(workers)


def new_report(tag: str | None, experiment: str, outdir: str | None) -> dict:
    """Return an empty run report for one period."""
    return {
        "period": tag,
        "case": None,
        "case_dir": None,
        "outdir": outdir,
        "model": None,
        "model_res": None,
        "experiment": experiment,
        "data_version": None,
        "variant_label": None,
        "ts_workers": None,
        "cmor_workers": None,
        "skipped": [],
        "steps": [],
        "invocations": [],
        "source": RUN_LOG_NAME,
    }


def parse_run_log(text: str, outdir: str | None = None) -> dict[str | None, dict]:
    """Return the run report of each period in a run.log, keyed by period.

    A later run of a period replaces the result of each step it ran again. A
    run that stopped before it started any step belongs to no period and is
    left out.
    """
    reports: dict[str | None, dict] = {}
    report = None
    invocation = None
    started_at = None
    log_dir = None
    pending: dict[str, dict] = {}
    in_skipped = False

    for line in text.splitlines():
        banner = BANNER.match(line)
        if banner:
            started_at = banner.group(1)
            report = invocation = log_dir = None
            pending = {}
            in_skipped = False
            continue

        logged = LOGGED.match(line)
        if not logged:
            if line == SKIPPED_HEADING:
                in_skipped = True
                if report is not None:
                    report["skipped"] = []
            elif in_skipped and line.startswith("    ") and report is not None:
                report["skipped"].append(line.strip())
            else:
                in_skipped = False
            continue

        in_skipped = False
        stamp = f"{logged.group(1)}T{logged.group(2)}"
        message = logged.group(3)
        if invocation is not None:
            invocation["finished"] = stamp

        running = RUNNING.match(message)
        if running:
            tag, experiment = running.group(2), running.group(3)
            report = reports.setdefault(tag, new_report(tag, experiment, outdir))
            report["experiment"] = experiment
            invocation = {"started": started_at, "finished": stamp, "command": None}
            report["invocations"].append(invocation)
            continue

        directory = LOG_DIR.match(message)
        if directory:
            log_dir = directory.group(1)
            continue

        step = STEP.match(message)
        if not step or report is None:
            continue
        key, rest = step.groups()
        stage, realm, frequency = split_key(key)
        if rest == "already done, skipping":
            continue

        passed, failed, noted = (
            PASSED.match(rest),
            FAILED.match(rest),
            NOTED.match(rest),
        )
        if passed:
            returncode = remarked_returncode(stage, passed.group(2))
            seconds = float(passed.group(1))
            log = f"{log_dir}/{key}.log" if log_dir else None
        elif failed:
            returncode, seconds = int(failed.group(1)), float(failed.group(2))
            log = failed.group(3)
        elif noted and noted_returncode(stage, noted.group(1)) is not None:
            returncode = noted_returncode(stage, noted.group(1))
            seconds, log = float(noted.group(2)), noted.group(3)
        else:
            # The line that starts a step carries its command.
            pending[key] = {"started": stamp, "command": rest}
            describe_from_command(report, stage, shlex.split(rest))
            continue

        start = pending.pop(key, {})
        argv = shlex.split(start.get("command", ""))
        # A validation step names its workers --plot-workers.
        workers = option(argv, "--workers") or option(argv, "--plot-workers")
        label = outcome_label(stage, returncode)
        outcome = {
            "key": key,
            "stage": stage,
            "realm": realm,
            "frequency": frequency,
            "returncode": returncode,
            "outcome": label,
            "seconds": seconds,
            "workers": int(workers) if workers and workers.isdigit() else 1,
            "started": start.get("started"),
            "finished": stamp,
            "command": start.get("command"),
            "log": log,
        }
        note = OUTCOME_NOTES.get((stage, returncode))
        if note:
            outcome["note"] = note
        if label.startswith("FAILED") and log:
            outcome["log_tail"] = log_tail(Path(log))
        add_step_to_report(report, outcome)

    return {tag: report for tag, report in reports.items() if report["steps"]}


def parse_arguments():
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    parser.add_argument(
        "--outdir",
        required=True,
        help="Output directory of the run. It holds logs/run.log and cmor/.",
    )
    parser.add_argument(
        "--html-dir",
        default=None,
        help=(
            "Directory to write the run reports and index.html to. The default "
            "is <outdir>/cmor/validation_reports. Give one when that directory "
            "belongs to another user."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace a run report that already exists.",
    )
    return parser.parse_args()


def main() -> int:
    """Write the run reports and rebuild index.html."""
    args = parse_arguments()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    outdir = Path(args.outdir).expanduser().resolve()
    run_log = outdir / "logs" / RUN_LOG_NAME
    if not run_log.is_file():
        logger.error("No such run log: %s", run_log)
        return 2
    reports = parse_run_log(
        run_log.read_text(encoding="utf-8", errors="replace"), str(outdir)
    )
    if not reports:
        logger.error("%s records no finished step.", run_log)
        return 2

    cmor_root = outdir / "cmor"
    reports_dir = cmor_root / REPORTS_DIR
    written = 0
    for tag, report in reports.items():
        path = run_report_path(cmor_root, tag)
        if path.is_file() and not args.force:
            logger.info("Kept %s. Add --force to replace it.", path)
            continue
        if args.html_dir:
            path = Path(args.html_dir).expanduser().resolve() / path.name
        record_run_report(path, report)
        logger.info("Wrote %s with %d step(s).", path, len(report["steps"]))
        written += 1

    index = build_site(reports_dir, args.html_dir)
    logger.info("%d run report(s) written. The page is %s.", written, index)
    return 0


if __name__ == "__main__":
    sys.exit(main())
