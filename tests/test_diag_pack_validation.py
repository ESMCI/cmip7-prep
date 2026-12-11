"""Focused tests for NorESM diagnostic-package validation."""

# pylint: disable=wrong-import-position

from __future__ import annotations

import json
import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

import validate_cmor_output
from validate_cmor_output import (
    classify_diag_pack_variables,
    detect_diag_pack_fields,
    load_diag_pack_fields,
    resolve_diag_pack_states,
)
from build_validation_html import build_site, build_site_data, build_variable_rows
from run_reference_case import missing_variables_from_reports


class _StubMapping:  # pylint: disable=too-few-public-methods
    """A mapping that reports source fields from a dict."""

    def __init__(self, fields):
        self._fields = fields

    def timeseries_source_vars(self, cmip_name, _freq=None):
        """Return the time-varying source fields for one variable."""
        return list(self._fields.get(cmip_name, []))


def test_parse_args_accepts_enforced_diag_packs(monkeypatch, tmp_path):
    """One or both NorESM diagnostic packages can be enforced."""
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "validate_cmor_output.py",
            "--model",
            "noresm",
            "--source-id",
            "NorESM3-LM",
            "--realm",
            "aerosol",
            "--frequency",
            "mon",
            "--root-output-path",
            str(tmp_path),
            "--enforce-diag-pack",
            "cosp",
            "aerocom",
        ],
    )

    args = validate_cmor_output.parse_args()

    assert args.enforce_diag_pack == ["cosp", "aerocom"]


def test_load_diag_pack_fields_is_noresm_specific():
    """NorESM loads both full package lists; CESM has no package fields."""
    assert not load_diag_pack_fields("cesm")
    fields = load_diag_pack_fields("noresm")
    assert "DOD550" in fields["aerocom"]
    assert "CLDTOT_ISCCP" in fields["cosp"]


def test_detect_diag_pack_fields_uses_dot_delimited_filename_tokens(tmp_path):
    """Package fields match exact filename tokens, not partial names."""
    (tmp_path / "case.cam.h0.DOD550.185001-185912.nc").touch()
    (tmp_path / "case.cam.h0.XDOD550.185001-185912.nc").touch()
    pack_fields = {
        "aerocom": {"DOD550", "ABS550"},
        "cosp": {"CLDTOT_ISCCP"},
    }

    detected = detect_diag_pack_fields(tmp_path, pack_fields)

    assert detected["aerocom"] == {"DOD550"}
    assert detected["cosp"] == set()


def test_resolve_diag_pack_states_infers_independently(tmp_path):
    """One detected field turns on only that package."""
    (tmp_path / "case.cam.h0.DOD550.185001-185912.nc").touch()
    pack_fields = load_diag_pack_fields("noresm")

    states = resolve_diag_pack_states("noresm", tmp_path, pack_fields)

    assert states["aerocom"]["status"] == "on"
    assert states["aerocom"]["mode"] == "inferred"
    assert states["aerocom"]["source"] == "GenTS time series"
    assert states["aerocom"]["detected_fields"] == ["DOD550"]
    assert states["cosp"]["status"] == "off"
    assert states["cosp"]["mode"] == "inferred"
    assert states["cosp"]["detected_fields"] == []


def test_resolve_diag_pack_states_handles_no_timeseries_directory(tmp_path):
    """A missing directory has no evidence and infers both packages off."""
    states = resolve_diag_pack_states(
        "noresm", tmp_path / "missing", load_diag_pack_fields("noresm")
    )

    assert states["aerocom"]["status"] == "off"
    assert states["cosp"]["status"] == "off"
    assert states["aerocom"]["detected_fields"] == []
    assert states["cosp"]["detected_fields"] == []


def test_enforced_diag_pack_takes_precedence_without_detected_fields(tmp_path):
    """Enforcement turns a package on even when no field is found."""
    pack_fields = load_diag_pack_fields("noresm")

    states = resolve_diag_pack_states("noresm", tmp_path, pack_fields, {"cosp"})

    assert states["cosp"]["status"] == "on"
    assert states["cosp"]["mode"] == "enforced"
    assert states["cosp"]["source"] == "--enforce-diag-pack"
    assert states["cosp"]["detected_fields"] == []
    assert states["aerocom"]["status"] == "off"
    assert states["aerocom"]["mode"] == "inferred"


def test_diag_pack_inference_has_no_effect_for_cesm(tmp_path):
    """CESM package inference and enforcement are ignored."""
    states = resolve_diag_pack_states(
        "cesm", tmp_path, load_diag_pack_fields("cesm"), {"aerocom", "cosp"}
    )

    assert not states


def test_classify_diag_pack_variables_all_off():
    """Missing variables from packages that are all off are informational."""
    mapping = _StubMapping(
        {
            "aero": ["DOD550"],
            "cosp": ["CLDTOT_ISCCP"],
            "both": ["DOD550", "CLDTOT_ISCCP"],
            "ordinary": ["TREFHT"],
        }
    )
    pack_fields = {
        "aerocom": {"DOD550"},
        "cosp": {"CLDTOT_ISCCP"},
    }

    classified = classify_diag_pack_variables(
        ["aero", "cosp", "both", "ordinary"],
        mapping,
        "mon",
        pack_fields,
        set(),
    )

    assert [(item["variable"], item["status"]) for item in classified] == [
        ("aero", "requires_aerocom"),
        ("both", "requires_aerocom"),
        ("cosp", "requires_cosp"),
    ]


def test_classify_diag_pack_variables_active_package_restores_missing():
    """A package on makes its dependent variable ordinary missing."""
    mapping = _StubMapping(
        {
            "aero": ["DOD550"],
            "cosp": ["CLDTOT_ISCCP"],
            "both": ["DOD550", "CLDTOT_ISCCP"],
        }
    )
    pack_fields = {
        "aerocom": {"DOD550"},
        "cosp": {"CLDTOT_ISCCP"},
    }

    assert not classify_diag_pack_variables(
        ["aero"], mapping, "mon", pack_fields, {"aerocom"}
    )
    assert not classify_diag_pack_variables(
        ["cosp"], mapping, "mon", pack_fields, {"cosp"}
    )
    assert not classify_diag_pack_variables(
        ["both"], mapping, "mon", pack_fields, {"aerocom"}
    )


def test_build_report_excludes_inferred_off_diag_pack_from_missing(tmp_path):
    """An inferred-off package is informational and absent from ordinary missing."""
    variable = "od550aer_tavg-u-hxy-u"
    report = validate_cmor_output.build_report(
        args=SimpleNamespace(
            model="noresm",
            source_id="NorESM3-LM",
            realm="aerosol",
            experiment="piControl",
            frequency="mon",
            ensemble_member=None,
            root_output_path=str(tmp_path),
            enforce_diag_pack=[],
        ),
        yaml_path=tmp_path / "mapping.yaml",
        expected_variables=["tas_hxy", "pr_hxy", variable],
        log_records={},
        produced_files={"tas_hxy": []},
        dimension_inventory=[],
        inspection_errors=[],
        plot_outputs={"timeseries": {}, "maps": {}, "zonal": {}},
        variable_provenance={},
        mapped_elsewhere=[],
        unmapped_requested_variables=[],
        missing_variable_diagnosis=[],
        requires_diag_pack=[
            {
                "variable": variable,
                "status": "requires_aerocom",
                "packs": ["aerocom"],
                "disabled_packs": ["aerocom"],
                "source_fields": ["DOD550"],
            }
        ],
        diag_packs={
            "aerocom": {
                "status": "off",
                "mode": "inferred",
                "detected_fields": [],
                "source": "GenTS time series",
            }
        },
    )

    assert report["expected_but_not_produced"] == ["pr_hxy"]
    assert report["counts"]["mapped_variables"] == 3
    assert report["counts"]["expected_variables"] == 2
    assert report["counts"]["expected_variables"] == (
        report["counts"]["produced_variables"] + report["counts"]["missing_variables"]
    )
    assert report["counts"]["missing_variables"] == 1
    assert report["counts"]["requires_aerocom"] == 1
    assert report["counts"]["requires_diag_pack"] == 1
    assert report["diag_packs"]["aerocom"]["status"] == "off"
    assert {row["name"]: row["status"] for row in build_variable_rows(report, "")} == {
        "tas_hxy": "ok",
        "pr_hxy": "missing",
        variable: "requires_aerocom",
    }


def test_validation_html_overview_includes_mapped_column(tmp_path):
    """The overview distinguishes mapped diagnostics from expected output."""
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()
    html = build_site(reports_dir).read_text(encoding="utf-8")

    assert '"Subset", "Mapped", "Expected"' in html


def test_build_report_keeps_diag_pack_log_errors_actionable(tmp_path):
    """A CMOR failure remains an ordinary log error even if package is off."""
    variable = "od550aer_tavg-u-hxy-u"
    report = validate_cmor_output.build_report(
        args=SimpleNamespace(
            model="noresm",
            source_id="NorESM3-LM",
            realm="aerosol",
            experiment="piControl",
            frequency="mon",
            ensemble_member=None,
            root_output_path=str(tmp_path),
            enforce_diag_pack=[],
        ),
        yaml_path=tmp_path / "mapping.yaml",
        expected_variables=[variable],
        log_records={
            variable: [
                validate_cmor_output.LogRecord(
                    variable=variable,
                    path="cmor.log",
                    has_error=True,
                    has_success_marker=False,
                    error_lines=["Error: CMOR failed"],
                )
            ]
        },
        produced_files={},
        dimension_inventory=[],
        inspection_errors=[],
        plot_outputs={"timeseries": {}, "maps": {}, "zonal": {}},
        variable_provenance={},
        mapped_elsewhere=[],
        unmapped_requested_variables=[],
        missing_variable_diagnosis=[],
        requires_diag_pack=[
            {
                "variable": variable,
                "status": "requires_aerocom",
                "packs": ["aerocom"],
                "disabled_packs": ["aerocom"],
                "source_fields": ["DOD550"],
            }
        ],
    )

    assert report["variables_with_log_errors"] == [variable]
    assert report["expected_but_not_produced"] == [variable]
    assert report["requires_diag_pack"] == []
    assert report["counts"]["mapped_variables"] == 1
    assert report["counts"]["expected_variables"] == 1
    assert report["counts"]["missing_variables"] == 1


def test_inferred_off_package_does_not_fail_strict(tmp_path, monkeypatch):
    """No package fields and no enforcement make unwritten output informational."""
    variable = "od550aer_tavg-u-hxy-u"
    cmor_root = tmp_path / "cmor"
    (cmor_root / "CMIP").mkdir(parents=True)
    monkeypatch.setattr(
        validate_cmor_output,
        "get_requested_variables",
        lambda *_: [variable],
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "validate_cmor_output.py",
            "--model",
            "noresm",
            "--source-id",
            "NorESM3-LM",
            "--realm",
            "aerosol",
            "--frequency",
            "mon",
            "--root-output-path",
            str(cmor_root),
            "--strict",
        ],
    )

    assert validate_cmor_output.main() == validate_cmor_output.RAN_AND_PASSED

    report_dir = (
        cmor_root / "validation_reports" / "noresm_NorESM3-LM_aerosol_piControl_mon"
    )
    report = json.loads(
        (report_dir / "validation_summary.json").read_text(encoding="utf-8")
    )
    assert report["diag_packs"]["aerocom"]["status"] == "off"
    assert report["requires_diag_pack"][0]["variable"] == variable
    assert report["expected_but_not_produced"] == []
    assert (report_dir / "missing_variables.csv").read_text(encoding="utf-8") == ""
    assert variable in (report_dir / "requires_diag_pack.csv").read_text(
        encoding="utf-8"
    )


def test_enforced_package_fails_strict_and_enters_missing_csv(tmp_path, monkeypatch):
    """Enforcement restores ordinary missing and missing-only behavior."""
    variable = "od550aer_tavg-u-hxy-u"
    cmor_root = tmp_path / "cmor"
    (cmor_root / "CMIP").mkdir(parents=True)
    monkeypatch.setattr(
        validate_cmor_output,
        "get_requested_variables",
        lambda *_: [variable],
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "validate_cmor_output.py",
            "--model",
            "noresm",
            "--source-id",
            "NorESM3-LM",
            "--realm",
            "aerosol",
            "--frequency",
            "mon",
            "--root-output-path",
            str(cmor_root),
            "--strict",
            "--enforce-diag-pack",
            "aerocom",
        ],
    )

    assert validate_cmor_output.main() == validate_cmor_output.RAN_AND_FOUND_PROBLEMS

    report_dir = (
        cmor_root / "validation_reports" / "noresm_NorESM3-LM_aerosol_piControl_mon"
    )
    report = json.loads(
        (report_dir / "validation_summary.json").read_text(encoding="utf-8")
    )
    assert report["diag_packs"]["aerocom"]["status"] == "on"
    assert report["diag_packs"]["aerocom"]["mode"] == "enforced"
    assert report["requires_diag_pack"] == []
    assert report["expected_but_not_produced"] == [variable]
    assert variable in (report_dir / "missing_variables.csv").read_text(
        encoding="utf-8"
    )


def test_validation_html_carries_inferred_diag_pack_status():
    """A package-dependent variable gets a distinct informational HTML status."""
    data = build_site_data(
        [
            {
                "subset_id": "noresm_aerosol_piControl_mon",
                "expected_variables": ["od550aer_tavg-u-hxy-u"],
                "produced_variables": [],
                "expected_but_not_produced": [],
                "requires_diag_pack": [
                    {
                        "variable": "od550aer_tavg-u-hxy-u",
                        "status": "requires_aerocom",
                        "packs": ["aerocom"],
                        "source_fields": ["DOD550"],
                    }
                ],
                "diag_packs": {
                    "aerocom": {
                        "status": "off",
                        "mode": "inferred",
                        "detected_fields": [],
                        "source": "GenTS time series",
                    }
                },
            }
        ]
    )

    subset = data["subsets"][0]
    variable = subset["variables"][0]
    assert variable["status"] == "requires_aerocom"
    assert variable["diagnostic_packs"] == ["aerocom"]
    assert variable["diagnostic_source_fields"] == ["DOD550"]
    assert subset["diag_packs"]["aerocom"]["mode"] == "inferred"


@pytest.mark.parametrize(
    ("missing_csv", "expected"),
    [
        ("", {}),
        ("variable\nordinary_variable\n", {"mon": ["ordinary_variable"]}),
        ("variable\naerocom_variable\n", {"mon": ["aerocom_variable"]}),
    ],
)
def test_missing_variables_from_reports_honors_csv_classification(
    tmp_path, missing_csv, expected
):
    """Only variables written to missing_variables.csv are retried."""
    report = (
        tmp_path
        / "cmor"
        / "validation_reports"
        / "noresm_NorESM3-LM_aerosol_piControl_mon"
    )
    report.mkdir(parents=True)
    (report / "missing_variables.csv").write_text(missing_csv, encoding="utf-8")
    (report / "validation_summary.json").write_text(
        json.dumps({"scope": {"ensemble_member": None}}),
        encoding="utf-8",
    )

    assert (
        missing_variables_from_reports(
            tmp_path / "cmor",
            "noresm",
            "NorESM3-LM",
            "piControl",
            ["aerosol"],
            ["mon"],
        )
        == expected
    )
