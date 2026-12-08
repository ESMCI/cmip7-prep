"""Tests for scripts/run_report_from_log.py."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
# pylint: disable=wrong-import-position
from run_report_from_log import parse_run_log, split_key

OUT = "/out/case.cmor"
NAME = "run_reference_case:"
# The sample has the lines a run writes, which are longer than the limit.
# pylint: disable=line-too-long
RUN_LOG = f"""
==============================================================================
RUN STARTED 2026-11-26T09:00:00
==============================================================================
2026-11-26 09:00:01,100 ERROR {NAME} No such case directory: /nope

==============================================================================
RUN STARTED 2026-11-26T09:05:00
==============================================================================
2026-11-26 09:05:03,553 INFO {NAME} Running timeseries and fx and cmor and validate for years 1-150 of 1pctCO2-rad, over atmos.
2026-11-26 09:05:03,554 INFO {NAME} Each step's output goes to {OUT}/logs/1-150.
2026-11-26 09:05:03,555 INFO {NAME} [timeseries-atmos] python gen_timeseries.py --inputdir /cases/mycase/atm/hist --realm atmos --model noresm --workers 8
2026-11-26 14:42:56,355 INFO {NAME} [timeseries-atmos] ok in 20272.8s
2026-11-26 14:42:56,356 INFO {NAME} [cmor-atmos-fx] python cmor_driver.py --realm atmos --frequency fx --workers 8
2026-11-26 14:43:02,656 WARNING {NAME} [cmor-atmos-fx] warning after 6.3s -- see {OUT}/logs/1-150/cmor-atmos-fx.log
2026-11-26 14:43:13,757 INFO {NAME} [cmor-atmos-mon] python cmor_driver.py --realm atmos --frequency mon --model noresm --experiment 1pctCO2-rad --data-version v20261126 --workers 8 --model-res NorESM3-LM --variant-label r1i1p1f1
2026-11-26 15:12:22,257 ERROR {NAME} [cmor-atmos-mon] FAILED (exit 1) after 1748.5s -- see {OUT}/logs/1-150/cmor-atmos-mon.log
2026-11-26 15:12:22,258 INFO {NAME} [validate-atmos-mon] python validate_cmor_output.py --realm atmos --frequency mon --strict
2026-11-26 15:12:49,658 WARNING {NAME} [validate-atmos-mon] reported problems after 27.4s -- see {OUT}/logs/1-150/validate-atmos-mon.log

==============================================================================
REFERENCE CASE RUN
==============================================================================
  timeseries-atmos      20272.8s  ok
------------------------------------------------------------------------------
  1 ok, 1 reported problems, 1 with warnings, 1 failed, 22055.0s

  skipped:
    land: no history files for ['3hr']; this case did not write those streams

  logs for the failures:
    cmor-atmos-mon: {OUT}/logs/1-150/cmor-atmos-mon.log

==============================================================================
RUN STARTED 2026-11-27T08:00:00
==============================================================================
2026-11-27 08:00:03,553 INFO {NAME} Running cmor for years 1-150 of 1pctCO2-rad, over atmos.
2026-11-27 08:00:03,554 INFO {NAME} Each step's output goes to {OUT}/logs/1-150.
2026-11-27 08:00:03,555 INFO {NAME} [timeseries-atmos] already done, skipping
2026-11-27 08:00:03,556 INFO {NAME} [cmor-atmos-mon] python cmor_driver.py --realm atmos --frequency mon --workers 6
2026-11-27 08:29:12,056 INFO {NAME} [cmor-atmos-mon] ok in 1748.5s
"""
# pylint: enable=line-too-long


def steps_by_key(report):
    """Return a report's steps keyed by step key."""
    return {step["key"]: step for step in report["steps"]}


def test_the_fx_step_belongs_to_the_fx_stage():
    """cmor-<realm>-fx is the key of an fx step."""
    assert split_key("cmor-atmos-fx") == ("fx", "atmos", "fx")
    assert split_key("cmor-atmos-mon") == ("cmor", "atmos", "mon")
    assert split_key("timeseries-seaIce") == ("timeseries", "seaIce", None)


def test_a_run_log_gives_one_report_for_its_period():
    """The run that stopped before any step is left out."""
    reports = parse_run_log(RUN_LOG, OUT)
    assert list(reports) == ["1-150"]
    report = reports["1-150"]
    assert report["experiment"] == "1pctCO2-rad"
    assert report["case"] == "mycase"
    assert report["case_dir"] == "/cases/mycase"
    assert report["outdir"] == OUT
    assert report["data_version"] == "v20261126"
    assert report["model_res"] == "NorESM3-LM"
    assert report["ts_workers"] == 8
    assert report["skipped"] == [
        "land: no history files for ['3hr']; this case did not write those streams"
    ]
    assert [run["started"] for run in report["invocations"]] == [
        "2026-11-26T09:05:00",
        "2026-11-27T08:00:00",
    ]
    assert report["invocations"][1]["finished"] == "2026-11-27T08:29:12"


def test_each_step_carries_its_result_time_and_workers():
    """Every kind of result line is read."""
    steps = steps_by_key(parse_run_log(RUN_LOG, OUT)["1-150"])
    timeseries = steps["timeseries-atmos"]
    assert timeseries["outcome"] == "ok"
    assert timeseries["seconds"] == 20272.8
    assert timeseries["workers"] == 8
    assert timeseries["started"] == "2026-11-26T09:05:03"
    assert timeseries["finished"] == "2026-11-26T14:42:56"
    assert timeseries["log"] == f"{OUT}/logs/1-150/timeseries-atmos.log"
    assert steps["cmor-atmos-fx"]["stage"] == "fx"
    assert steps["cmor-atmos-fx"]["outcome"] == "ok"
    assert steps["cmor-atmos-fx"]["returncode"] == 5
    assert "note" in steps["cmor-atmos-fx"]
    assert steps["validate-atmos-mon"]["outcome"] == "reported problems"
    assert steps["validate-atmos-mon"]["returncode"] == 1
    assert steps["validate-atmos-mon"]["workers"] == 1


def test_a_step_logged_as_ok_with_nothing_to_write_keeps_its_note():
    """The remark after the time tells it from a step that wrote files."""
    text = RUN_LOG.replace(
        f"WARNING {NAME} [cmor-atmos-fx] warning after 6.3s -- see "
        f"{OUT}/logs/1-150/cmor-atmos-fx.log",
        f"INFO {NAME} [cmor-atmos-fx] ok in 6.3s, nothing to write",
    )
    step = steps_by_key(parse_run_log(text, OUT)["1-150"])["cmor-atmos-fx"]
    assert step["outcome"] == "ok"
    assert step["returncode"] == 5
    assert "note" in step
    assert step["log"] == f"{OUT}/logs/1-150/cmor-atmos-fx.log"


def test_a_later_run_replaces_the_result_of_a_step():
    """The failed CMOR step passed when it was run again."""
    steps = steps_by_key(parse_run_log(RUN_LOG, OUT)["1-150"])
    assert steps["cmor-atmos-mon"]["outcome"] == "ok"
    assert steps["cmor-atmos-mon"]["workers"] == 6
    assert steps["cmor-atmos-mon"]["started"] == "2026-11-27T08:00:03"


def test_a_log_without_a_finished_step_gives_no_report():
    """A run that only started has nothing to show."""
    text = RUN_LOG.split("[timeseries-atmos] ok in", maxsplit=1)[0]
    assert not parse_run_log(text, OUT)
