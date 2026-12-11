"""Tests for scripts/run_reference_case.py."""

import argparse
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
# pylint: disable=wrong-import-position
import run_reference_case
from run_reference_case import (
    add_step_to_report,
    completed_path,
    counts_as_done,
    log_tail,
    outcome_label,
    period_tag,
    read_completed,
    read_run_report,
    record_completed,
    missing_variables_from_reports,
    record_run_report,
    run_report_path,
    should_stop,
    start_run_report,
    step_label,
    step_log_dir,
)
from cmip7_prep.reference_run import Plan, Step


def test_parse_arguments_accepts_enforced_diag_packs(monkeypatch, tmp_path):
    """The runner accepts package enforcement."""
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_reference_case.py",
            "--case-dir",
            str(tmp_path),
            "--outdir",
            str(tmp_path / "out"),
            "--model",
            "noresm",
            "--model-res",
            "NorESM3-LM",
            "--experiment",
            "piControl",
            "--data-version",
            "v20200101",
            "--enforce-diag-pack",
            "aerocom",
            "cosp",
        ],
    )

    args = run_reference_case.parse_arguments()

    assert args.enforce_diag_pack == ["aerocom", "cosp"]


def test_main_passes_enforced_diag_packs_to_build_plan(monkeypatch, tmp_path):
    """The runner forwards supplied package choices only to validation planning."""
    monkeypatch.setattr(run_reference_case, "_start_run_log", lambda _: tmp_path)
    monkeypatch.setattr(run_reference_case, "validate_cv", lambda *_: None)
    captured = {}

    def fake_build_plan(**kwargs):
        captured.update(kwargs)
        return Plan(steps=[Step("validate-aerosol-mon", "validate", "aerosol", [])])

    monkeypatch.setattr(run_reference_case, "build_plan", fake_build_plan)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_reference_case.py",
            "--case-dir",
            str(tmp_path),
            "--outdir",
            str(tmp_path / "out"),
            "--model",
            "noresm",
            "--model-res",
            "NorESM3-LM",
            "--experiment",
            "piControl",
            "--data-version",
            "v20200101",
            "--dry-run",
            "--enforce-diag-pack",
            "cosp",
        ],
    )

    run_reference_case.main()

    assert captured["enforce_diag_packs"] == ["cosp"]


class TestCountsAsDone:
    """Tests for which finished steps a later resume should skip."""

    @pytest.mark.parametrize("stage", ["timeseries", "cmor", "validate"])
    def test_a_step_that_succeeded_is_done(self, stage):
        """Whatever the stage."""
        assert counts_as_done(stage, 0) is True

    @pytest.mark.parametrize("stage", ["timeseries", "cmor"])
    def test_a_step_that_failed_is_not_done(self, stage):
        """It has to be run again; nothing downstream can proceed without it."""
        assert counts_as_done(stage, 1) is False

    def test_validation_that_found_problems_is_done(self):
        """Exit 1 means it ran and reported. --strict fails it while any
        requested variable is missing, so recording it only on success meant
        every resume repeated all of it."""
        assert counts_as_done("validate", 1) is True

    def test_validation_that_could_not_run_is_not_done(self):
        """Exit 3 is the validator saying it crashed -- nothing to show, so it
        has to be tried again rather than recorded."""
        assert counts_as_done("validate", 3) is False

    @pytest.mark.parametrize("returncode", [2, 137, -15])
    def test_any_other_ending_is_not_done(self, returncode):
        """An argument error, a kill, a signal: none of them ran."""
        assert counts_as_done("validate", returncode) is False

    def test_a_time_series_step_missing_a_frequency_is_done(self):
        """Exit 4 says a frequency has no output, which a rerun cannot change."""
        assert counts_as_done("timeseries", 4) is True

    def test_a_cmor_step_with_nothing_to_write_is_done(self):
        """Exit 5 says the data request asked for nothing this realm supplies."""
        assert counts_as_done("cmor", 5) is True

    def test_exit_5_from_another_stage_is_not_done(self):
        """Only the CMOR step gives exit 5 that meaning."""
        assert counts_as_done("timeseries", 5) is False

    def test_exit_4_from_another_stage_is_not_done(self):
        """Only the time series step gives exit 4 that meaning."""
        assert counts_as_done("cmor", 4) is False


class TestStepLabel:
    """Tests for how a step reads in the list of what a run will do."""

    def test_a_step_with_a_frequency_names_it(self):
        """A CMOR step runs one realm at one frequency."""
        step = Step(
            key="cmor-atmos-mon",
            stage="cmor",
            realm="atmos",
            command=[],
            frequency="mon",
        )
        assert step_label(step) == "atmos mon"

    def test_a_time_series_step_names_only_the_realm(self):
        """It covers every frequency of the realm, so it carries none."""
        step = Step(
            key="timeseries-atmos", stage="timeseries", realm="atmos", command=[]
        )
        assert step_label(step) == "atmos"


class TestOutcomeLabel:
    """Tests for how a finished step reads in the summary table."""

    @pytest.mark.parametrize("stage", ["timeseries", "cmor", "validate"])
    def test_success_is_ok(self, stage):
        """Whatever the stage."""
        assert outcome_label(stage, 0) == "ok"

    def test_a_time_series_step_missing_a_frequency_is_a_warning(self):
        """Not ok, because something is absent; not a failure, because the
        case never wrote it."""
        assert outcome_label("timeseries", 4) == "warning"

    def test_a_cmor_step_with_nothing_to_write_is_ok(self):
        """The data request asks for nothing this realm and frequency has."""
        assert outcome_label("cmor", 5) == "ok"

    def test_a_cmor_step_that_wrote_none_of_its_variables_fails(self):
        """Exit 1 means every variable it tried broke, which is not a warning."""
        assert outcome_label("cmor", 1) == "FAILED (1)"

    def test_validation_finding_problems_is_a_report(self):
        """Reporting is what it is for."""
        assert outcome_label("validate", 1) == "reported problems"

    @pytest.mark.parametrize(
        "stage,returncode", [("timeseries", 1), ("cmor", 4), ("validate", 3)]
    )
    def test_anything_else_is_a_failure(self, stage, returncode):
        """Including exit 4 from a stage that does not define it."""
        assert outcome_label(stage, returncode) == f"FAILED ({returncode})"


class TestShouldStop:
    """Tests for which results end the rest of the run."""

    @pytest.mark.parametrize("stage", ["timeseries", "cmor", "validate"])
    def test_success_never_stops(self, stage):
        """Whatever the stage."""
        assert should_stop(stage, 0, keep_going=False) is False

    def test_a_time_series_step_missing_a_frequency_does_not_stop(self):
        """The remaining realms are unaffected by it."""
        assert should_stop("timeseries", 4, keep_going=False) is False

    def test_a_cmor_step_with_nothing_to_write_does_not_stop(self):
        """A realm the data request asks nothing of should not end the run."""
        assert should_stop("cmor", 5, keep_going=False) is False

    def test_a_failed_fx_step_does_not_stop(self):
        """The time-dependent steps after it read the time series, not fx."""
        assert should_stop("fx", 1, keep_going=False) is False

    def test_an_fx_step_with_nothing_to_write_is_ok(self):
        """A realm whose mapping has no time-invariant variables."""
        assert outcome_label("fx", 5) == "ok"
        assert counts_as_done("fx", 5) is True

    def test_a_failed_fx_step_is_reported_and_rerun(self):
        """Reported as a failure, and not recorded, so a resume retries it."""
        assert outcome_label("fx", 1) == "FAILED (1)"
        assert counts_as_done("fx", 1) is False

    def test_a_failed_time_series_step_stops(self):
        """Everything after it would read input that is not there."""
        assert should_stop("timeseries", 1, keep_going=False) is True

    def test_keep_going_overrides_a_failure(self):
        """That is what it is for."""
        assert should_stop("timeseries", 1, keep_going=True) is False


class TestPeriodTag:
    """Tests for naming the period a run covers."""

    def test_a_tag_from_the_years(self):
        """First and last, whatever the increment between them."""
        assert period_tag("1:50:10") == "1-50"
        assert period_tag("51:100:10") == "51-100"
        assert period_tag("1526:1535:5") == "1526-1535"

    def test_no_years_means_no_tag(self):
        """Behaviour then is exactly as it was before periods existed."""
        assert period_tag(None) is None
        assert period_tag("") is None

    def test_two_periods_get_different_tags(self):
        """Which is the whole point: they must not share a progress file."""
        assert period_tag("1:50:10") != period_tag("51:100:10")


class TestWhereProgressAndLogsGo:
    """Tests that two periods keep their own records."""

    def test_progress_is_per_period(self, tmp_path):
        """Years 51-100 must not read years 1-50 as already done."""
        first = completed_path(tmp_path, "1-50")
        second = completed_path(tmp_path, "51-100")
        assert first != second
        record_completed(first, {"cmor-atmos-mon"})
        assert read_completed(first) == {"cmor-atmos-mon"}
        assert read_completed(second) == set()

    def test_step_logs_are_per_period(self, tmp_path):
        """So finishing one period cannot overwrite another's logs."""
        assert step_log_dir(tmp_path, "1-50") != step_log_dir(tmp_path, "51-100")
        assert step_log_dir(tmp_path, "1-50") == tmp_path / "logs" / "1-50"

    def test_without_a_period_nothing_changes(self, tmp_path):
        """The old paths, for a run given no --years."""
        assert completed_path(tmp_path, None) == tmp_path / "completed_steps.json"
        assert step_log_dir(tmp_path, None) == tmp_path / "logs"

    def test_a_missing_progress_file_is_not_an_error(self, tmp_path):
        """A first run has nothing recorded yet."""
        assert read_completed(completed_path(tmp_path, "1-50")) == set()


def test_missing_variables_are_read_from_selected_validation_reports(tmp_path):
    """Missing-only reruns consume the validator's persistent CSV output."""
    report = tmp_path / "validation_reports" / "noresm_NorESM3-LM_land_piControl_mon"
    report.mkdir(parents=True)
    (report / "missing_variables.csv").write_text(
        "variable,reason\ncSoilPools_tavg-u-hxy-lnd,failed\n",
        encoding="utf-8",
    )
    (report / "validation_summary.json").write_text(
        json.dumps({"scope": {"ensemble_member": None}}), encoding="utf-8"
    )
    assert missing_variables_from_reports(
        tmp_path,
        "noresm",
        "NorESM3-LM",
        "piControl",
        ["land"],
        ["mon"],
    ) == {"mon": ["cSoilPools_tavg-u-hxy-lnd"]}


@pytest.mark.parametrize(
    ("report_member", "requested_member", "matches"),
    [
        ("r1i1p1f1", "r1i1p1f1", True),
        ("r1i1p1f1", "r2i1p1f1", False),
        (None, "r2i1p1f1", False),
        ("r1i1p1f1", None, False),
        (None, None, True),
    ],
)
def test_missing_only_checks_each_report_ensemble(
    tmp_path, report_member, requested_member, matches
):
    """A missing list is valid only for the ensemble scope it was built for."""
    root = tmp_path / "validation_reports"
    for frequency, member in [("day", requested_member), ("mon", report_member)]:
        report = root / f"noresm_NorESM3-LM_land_piControl_{frequency}"
        report.mkdir(parents=True)
        (report / "missing_variables.csv").write_text(
            "variable\n" + ("missing\n" if frequency == "day" else ""),
            encoding="utf-8",
        )
        (report / "validation_summary.json").write_text(
            json.dumps({"scope": {"ensemble_member": member}}), encoding="utf-8"
        )
    args = (tmp_path, "noresm", "NorESM3-LM", "piControl", ["land"])
    if matches:
        assert missing_variables_from_reports(
            *args, variant_label=requested_member
        ) == {"day": ["missing"]}
    else:
        with pytest.raises(ValueError, match="ensemble"):
            missing_variables_from_reports(*args, variant_label=requested_member)


@pytest.mark.parametrize("summary", [None, "not json", "{}", '{"scope": {}}'])
def test_missing_only_rejects_unknown_report_scope(tmp_path, summary):
    """Missing or unreadable scope cannot establish which member was checked."""
    report = tmp_path / "validation_reports" / "noresm_NorESM3-LM_land_piControl_mon"
    report.mkdir(parents=True)
    (report / "missing_variables.csv").write_text("variable\n", encoding="utf-8")
    if summary is not None:
        (report / "validation_summary.json").write_text(summary, encoding="utf-8")
    with pytest.raises(ValueError, match="ensemble"):
        missing_variables_from_reports(
            tmp_path, "noresm", "NorESM3-LM", "piControl", ["land"]
        )


def test_missing_only_passes_variant_label_to_report_reader(tmp_path, monkeypatch):
    """A complete report for another member must not end the run as complete."""
    report = (
        tmp_path
        / "out"
        / "cmor"
        / "validation_reports"
        / "noresm_NorESM3-LM_land_piControl_mon"
    )
    report.mkdir(parents=True)
    (report / "missing_variables.csv").write_text("variable\n", encoding="utf-8")
    (report / "validation_summary.json").write_text(
        json.dumps({"scope": {"ensemble_member": "r1i1p1f1"}}), encoding="utf-8"
    )
    monkeypatch.setattr(run_reference_case, "_start_run_log", lambda _: tmp_path)
    monkeypatch.setattr(run_reference_case, "validate_cv", lambda *_: None)
    monkeypatch.setattr(
        run_reference_case, "source_id_for_resolution", lambda *_: "NorESM3-LM"
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_reference_case.py",
            "--case-dir",
            str(tmp_path),
            "--outdir",
            str(tmp_path / "out"),
            "--model",
            "noresm",
            "--model-res",
            "NorESM3-LM",
            "--experiment",
            "piControl",
            "--data-version",
            "v20200101",
            "--realms",
            "land",
            "--missing-only",
            "--variant-label",
            "r2i1p1f1",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        run_reference_case.main()
    assert exc.value.code == 2


def test_missing_only_fx_report_builds_a_plan(tmp_path, monkeypatch, capsys):
    """The CLI carries an fx-only missing list through to the planner."""
    case = tmp_path / "case"
    (case / "lnd" / "hist").mkdir(parents=True)
    out = tmp_path / "out"
    report = out / "cmor" / "validation_reports" / "noresm_NorESM3-LM_land_piControl_fx"
    report.mkdir(parents=True)
    fixed = "mrsofc_ti-u-hxy-lnd"
    (report / "missing_variables.csv").write_text(
        f"variable\n{fixed}\n", encoding="utf-8"
    )
    (report / "validation_summary.json").write_text(
        json.dumps({"scope": {"ensemble_member": None}}), encoding="utf-8"
    )
    monkeypatch.setattr(run_reference_case, "_start_run_log", lambda _: tmp_path)
    monkeypatch.setattr(run_reference_case, "validate_cv", lambda *_: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_reference_case.py",
            "--case-dir",
            str(case),
            "--outdir",
            str(out),
            "--model",
            "noresm",
            "--model-res",
            "NorESM3-LM",
            "--experiment",
            "piControl",
            "--data-version",
            "v20200101",
            "--realms",
            "land",
            "--frequencies",
            "fx",
            "--missing-only",
            "--dry-run",
        ],
    )
    run_reference_case.main()
    output = capsys.readouterr().out
    assert fixed in output
    assert "cmor_driver.py" in output
    assert "validate_cmor_output.py" in output
    assert "gen_timeseries.py" not in output


@pytest.mark.parametrize(
    ("selection", "refresh"),
    [(["--missing-only"], True), (["--variables", "some_variable"], False)],
)
def test_main_only_refreshes_full_reports_for_missing_only(
    tmp_path, monkeypatch, selection, refresh
):
    """The CLI passes the repair mode to the planner, including on dry runs."""
    monkeypatch.setattr(run_reference_case, "_start_run_log", lambda _: tmp_path)
    monkeypatch.setattr(run_reference_case, "validate_cv", lambda *_: None)
    monkeypatch.setattr(
        run_reference_case, "source_id_for_resolution", lambda *_: "NorESM3-LM"
    )
    monkeypatch.setattr(
        run_reference_case,
        "missing_variables_from_reports",
        lambda *_: {"mon": ["some_variable"]},
    )
    captured = {}

    def fake_build_plan(**kwargs):
        captured.update(kwargs)
        return Plan(steps=[Step("validate-land-mon", "validate", "land", [])])

    monkeypatch.setattr(run_reference_case, "build_plan", fake_build_plan)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_reference_case.py",
            "--case-dir",
            str(tmp_path),
            "--outdir",
            str(tmp_path / "out"),
            "--model",
            "noresm",
            "--model-res",
            "NorESM3-LM",
            "--experiment",
            "piControl",
            "--data-version",
            "v20200101",
            "--dry-run",
            *selection,
        ],
    )

    run_reference_case.main()
    assert captured["refresh_full_validation"] is refresh


def _run_arguments(tmp_path):
    """Return the arguments the run report reads from the command line."""
    return argparse.Namespace(
        case_dir=str(tmp_path / "archive" / "mycase"),
        outdir=str(tmp_path / "out"),
        model="noresm",
        model_res="NorESM3-LM",
        experiment="piControl",
        data_version="v20261201",
        variant_label="r1i1p1f1",
        ts_workers=8,
        cmor_workers=4,
    )


# Tests for the record of a run that index.html shows.


def test_it_is_beside_the_validation_reports(tmp_path):
    """The index page is built from that directory."""
    path = run_report_path(tmp_path / "cmor", "1-50")
    assert path == tmp_path / "cmor" / "validation_reports" / "run_report_1-50.json"


def test_each_period_has_its_own(tmp_path):
    """Years 51-100 must not replace the report of years 1-50."""
    root = tmp_path / "cmor"
    assert run_report_path(root, "1-50") != run_report_path(root, "51-100")
    assert run_report_path(root, None).name == "run_report.json"


def test_it_names_the_case_and_how_the_run_was_started(tmp_path):
    """The case is named by its directory, and the command is kept."""
    path = run_report_path(tmp_path / "cmor", "1-50")
    report = start_run_report(path, _run_arguments(tmp_path), "1-50", ["skipped"])

    assert report["case"] == "mycase"
    assert report["period"] == "1-50"
    assert report["cmor_workers"] == 4
    assert report["skipped"] == ["skipped"]
    assert len(report["invocations"]) == 1
    assert report["invocations"][0]["finished"] is None


def test_a_repeated_run_keeps_the_earlier_steps(tmp_path):
    """Repairing one realm must not lose the times of the others."""
    path = run_report_path(tmp_path / "cmor", "1-50")
    first = start_run_report(path, _run_arguments(tmp_path), "1-50", [])
    add_step_to_report(first, {"key": "cmor-atmos-mon", "seconds": 10.0})
    record_run_report(path, first)

    second = start_run_report(path, _run_arguments(tmp_path), "1-50", [])

    assert [step["key"] for step in second["steps"]] == ["cmor-atmos-mon"]
    assert len(second["invocations"]) == 2


def test_a_step_run_again_replaces_its_earlier_result():
    """The report holds one result for each step, the latest."""
    report = {"steps": [{"key": "a", "seconds": 1.0}, {"key": "b", "seconds": 2.0}]}

    add_step_to_report(report, {"key": "a", "seconds": 5.0})
    add_step_to_report(report, {"key": "c", "seconds": 3.0})

    assert [step["key"] for step in report["steps"]] == ["a", "b", "c"]
    assert report["steps"][0]["seconds"] == 5.0


def test_a_missing_report_is_not_an_error(tmp_path):
    """A first run has no report yet."""
    assert read_run_report(tmp_path / "run_report.json") == {}


def test_the_end_of_a_step_log_is_kept(tmp_path):
    """A reader of the page may not be able to open the log itself."""
    log = tmp_path / "step.log"
    log.write_text("\n".join(f"line {number}" for number in range(100)))

    assert log_tail(log, 3) == ["line 97", "line 98", "line 99"]
    assert log_tail(tmp_path / "absent.log") == []
