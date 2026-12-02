"""Tests for scripts/validate_cmor_output.py."""

# pylint: disable=wrong-import-position

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

import validate_cmor_output
from validate_cmor_output import (
    classify_diag_pack_variables,
    collect_log_records,
    diagnose_missing_variables,
    load_diag_pack_fields,
    parse_log_variable,
    resolve_cmip_root,
    resolve_timeseries_dir,
    scan_output_tree,
    select_produced_files,
    summarize_dimension_inventory,
)
from build_validation_html import INDEX_HTML, build_site_data, collect_reports


def test_resolve_cmip_root_accepts_parent(tmp_path):
    """A parent directory containing CMIP7/CMIP resolves to CMIP7."""
    cmip_root = tmp_path / "CMIP7" / "CMIP"
    cmip_root.mkdir(parents=True)
    assert resolve_cmip_root(tmp_path) == tmp_path / "CMIP7"


def test_resolve_cmip_root_accepts_direct_cmip7(tmp_path):
    """A direct CMIP7 path resolves unchanged."""
    cmip_root = tmp_path / "CMIP7" / "CMIP"
    cmip_root.mkdir(parents=True)
    print(resolve_cmip_root(tmp_path))
    assert resolve_cmip_root(tmp_path) == tmp_path / "CMIP7"


def test_parse_args_accepts_only_source_ids_for_selected_model(monkeypatch, tmp_path):
    """Source IDs are constrained to the selected model's valid names."""
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "validate_cmor_output.py",
            "--model",
            "noresm",
            "--source-id",
            "NorESM3-MM",
            "--realm",
            "atmos",
            "--frequency",
            "mon",
            "--root-output-path",
            str(tmp_path),
        ],
    )

    args = validate_cmor_output.parse_args()

    assert args.source_id == "NorESM3-MM"


def test_parse_args_rejects_source_id_from_another_model(monkeypatch, tmp_path):
    """A globally valid source ID cannot be paired with the wrong model."""
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "validate_cmor_output.py",
            "--model",
            "noresm",
            "--source-id",
            "CESM3",
            "--realm",
            "atmos",
            "--frequency",
            "mon",
            "--root-output-path",
            str(tmp_path),
        ],
    )

    with pytest.raises(SystemExit, match="2"):
        validate_cmor_output.parse_args()


def test_parse_args_accepts_multiple_cam_diag_packs(monkeypatch, tmp_path):
    """The enabled CAM diagnostic packages are parsed as a list."""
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
            "--cam-diag-pack",
            "cosp",
            "aerocom",
        ],
    )

    args = validate_cmor_output.parse_args()

    assert args.cam_diag_pack == ["cosp", "aerocom"]


def test_parse_log_variable_extracts_variable_name():
    """CMOR log names carry the branded variable name."""
    assert parse_log_variable(Path("cmor_tas_glb_mon_1-10.log")) == "tas"


def test_collect_log_records_filters_to_expected_variables(tmp_path):
    """Only expected variables should be kept when collecting logs."""
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    (log_dir / "cmor_tas_glb_mon_1-10.log").write_text(
        "ERROR: something failed\n", encoding="utf-8"
    )
    (log_dir / "cmor_pr_glb_mon_1-10.log").write_text("all good\n", encoding="utf-8")

    records = collect_log_records(log_dir, {"tas"})
    assert sorted(records) == ["tas"]
    assert records["tas"][0].has_error is True


def test_collect_log_records_filters_to_the_frequency(tmp_path):
    """A variable written at two frequencies has a log for each, and the
    errors of one say nothing about the other."""
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    (log_dir / "cmor_tas_glb_mon_1-10.log").write_text("all good\n", encoding="utf-8")
    (log_dir / "cmor_tas_glb_day_1-10.log").write_text(
        "ERROR: something failed\n", encoding="utf-8"
    )

    monthly = collect_log_records(log_dir, {"tas"}, "mon")
    assert monthly["tas"][0].has_error is False

    daily = collect_log_records(log_dir, {"tas"}, "day")
    assert daily["tas"][0].has_error is True


def test_scan_output_tree_inventories_dims(tmp_path):
    """Produced CMOR files should be discovered and their dims inventoried."""
    file_path = (
        tmp_path
        / "CMIP7"
        / "CMIP"
        / "NCC"
        / "NorESM3"
        / "piControl"
        / "r1i1p1f1"
        / "glb"
        / "mon"
        / "tas"
        / "hxy"
        / "gr"
        / "tas_Amon_noresm_piControl_r1i1p1f1_gr_185001-185012.nc"
    )
    file_path.parent.mkdir(parents=True)
    data = xr.Dataset(
        {
            "tas": xr.DataArray(
                np.ones((2, 3, 4), dtype=np.float32),
                dims=("time", "lat", "lon"),
                coords={
                    "time": np.array([0, 1]),
                    "lat": np.array([-10.0, 0.0, 10.0]),
                    "lon": np.array([0.0, 90.0, 180.0, 270.0]),
                },
            )
        }
    )
    data.to_netcdf(file_path)

    produced, inventory, errors = scan_output_tree(
        tmp_path / "CMIP7",
        model="noresm",
        source_id="NorESM3",
        experiment="piControl",
        frequency="mon",
        expected_variables={"tas_hxy"},
        ensemble_member=None,
    )
    print(produced)
    assert sorted(produced) == ["tas_hxy"]
    assert not errors
    summary = summarize_dimension_inventory(inventory)
    assert summary[0]["variable"] == "tas"
    assert summary[0]["dims"] == ["time, lat, lon"]
    assert summary[0]["grid_types"] == ["gr"]


def test_scan_output_tree_can_find_a_cross_realm_variable_by_full_brand(tmp_path):
    """Cross-realm brands are checked against the shared CMIP variable path."""
    cmip_root = tmp_path / "CMIP7"
    file_path = (
        cmip_root
        / "CMIP"
        / "NCC"
        / "NorESM3"
        / "piControl"
        / "r1i1p1f1"
        / "glb"
        / "mon"
        / "abs550bc"
        / "tavg-u-hxy-u"
        / "gr"
        / "abs550bc_Amon_noresm_piControl_r1i1p1f1_gr_185001-185012.nc"
    )
    file_path.parent.mkdir(parents=True)
    xr.Dataset({"abs550bc": (("time", "lat", "lon"), np.ones((1, 2, 2)))}).to_netcdf(
        file_path
    )

    produced, inventory, errors = scan_output_tree(
        cmip_root,
        model="noresm",
        source_id="NorESM3",
        experiment="piControl",
        frequency="mon",
        expected_variables={"abs550bc_tavg-u-hxy-u"},
    )

    assert list(produced) == ["abs550bc_tavg-u-hxy-u"]
    assert inventory[0].variable == "abs550bc"
    assert not errors


def test_missing_branded_variable_is_not_hidden_by_shared_root_name(tmp_path):
    """A produced hur brand must not make a different missing hur brand appear."""
    cmip_root = tmp_path / "CMIP7"
    produced_brand = "hur_tavg-p19-hxy-air"
    missing_brand = "hur_tavg-p19-hxy-u"
    file_path = (
        cmip_root
        / "CMIP"
        / "NCC"
        / "NorESM3"
        / "piControl"
        / "r1i1p1f1"
        / "glb"
        / "mon"
        / "hur"
        / "tavg-p19-hxy-air"
        / "gr"
        / "hur_Amon_noresm_piControl_r1i1p1f1_gr_000101-000112.nc"
    )
    file_path.parent.mkdir(parents=True)
    xr.Dataset(
        {
            "hur": (
                ("time", "plev", "lat", "lon"),
                np.ones((1, 1, 2, 2)),
            )
        }
    ).to_netcdf(file_path)
    ownership, expected_variables = validate_cmor_output.classify_validation_variables(
        {produced_brand, missing_brand},
        {produced_brand: ("atmos",), missing_brand: ("atmos",)},
        "atmos",
        {produced_brand: {}, missing_brand: {}},
    )

    scanned_files, inventory, errors = scan_output_tree(
        cmip_root,
        model="noresm",
        source_id="NorESM3",
        experiment="piControl",
        frequency="mon",
        expected_variables=set(expected_variables),
    )
    produced_files = select_produced_files(expected_variables, scanned_files)
    report = validate_cmor_output.build_report(
        args=SimpleNamespace(
            model="noresm",
            source_id="NorESM3",
            realm="atmos",
            experiment="piControl",
            frequency="mon",
            ensemble_member="r1i1p1f1",
            root_output_path=str(tmp_path),
        ),
        yaml_path=tmp_path / "mapping.yaml",
        expected_variables=expected_variables,
        log_records={},
        produced_files=produced_files,
        dimension_inventory=[],
        inspection_errors=errors,
        plot_outputs={"timeseries": {}, "maps": {}, "zonal": {}},
        variable_provenance={},
        mapped_elsewhere=[],
        unmapped_requested_variables=[],
        missing_variable_diagnosis=[],
    )

    assert ownership.owned_here == {produced_brand, missing_brand}
    assert list(scanned_files) == [produced_brand]
    assert inventory[0].variable == "hur"
    assert report["produced_variables"] == [produced_brand]
    assert report["expected_but_not_produced"] == [missing_brand]


def test_collect_reports_prefers_source_specific_over_legacy_reports(tmp_path):
    """Old pooled reports do not appear beside their source-specific replacement."""
    reports = tmp_path / "validation_reports"
    legacy = reports / "noresm_atmos_piControl_mon"
    current = reports / "noresm_NorESM3-LM_atmos_piControl_mon"
    legacy.mkdir(parents=True)
    current.mkdir(parents=True)
    base_scope = {
        "model": "noresm",
        "realm": "atmos",
        "experiment": "piControl",
        "frequency": "mon",
        "ensemble_member": None,
    }
    (legacy / "validation_summary.json").write_text(
        json.dumps({"scope": base_scope}), encoding="utf-8"
    )
    (current / "validation_summary.json").write_text(
        json.dumps({"scope": {**base_scope, "source_id": "NorESM3-LM"}}),
        encoding="utf-8",
    )

    collected = collect_reports(reports)

    assert [report["subset_id"] for report in collected] == [
        "noresm_NorESM3-LM_atmos_piControl_mon"
    ]


def test_scan_output_tree_uses_only_selected_source_id(tmp_path):
    """Files from other resolutions are excluded from validation and overlap checks."""
    cmip_root = tmp_path / "CMIP7"
    expected = "tas_hxy"
    paths = []
    for source_id in ("NorESM3-LM", "NorESM3-MM"):
        file_path = (
            cmip_root
            / "CMIP"
            / "NCC"
            / source_id
            / "piControl"
            / "r1i1p1f1"
            / "glb"
            / "mon"
            / "tas"
            / "hxy"
            / "gr"
            / f"tas_Amon_noresm_piControl_r1i1p1f1_gr_{source_id}.nc"
        )
        file_path.parent.mkdir(parents=True)
        xr.Dataset({"tas": (("time", "lat", "lon"), np.ones((1, 2, 2)))}).to_netcdf(
            file_path
        )
        paths.append(file_path)

    produced, inventory, errors = scan_output_tree(
        cmip_root,
        model="noresm",
        source_id="NorESM3-LM",
        experiment="piControl",
        frequency="mon",
        expected_variables={expected},
    )

    assert produced[expected] == [paths[0]]
    assert len(inventory) == 1
    assert not errors


def test_default_report_dir_separates_source_ids(tmp_path):
    """Resolution-specific validation reports do not overwrite each other."""
    base_args = {
        "root_output_path": str(tmp_path),
        "model": "noresm",
        "realm": "atmos",
        "experiment": "piControl",
        "frequency": "mon",
    }

    lm_dir = validate_cmor_output.default_report_dir(
        SimpleNamespace(**base_args, source_id="NorESM3-LM")
    )
    mm_dir = validate_cmor_output.default_report_dir(
        SimpleNamespace(**base_args, source_id="NorESM3-MM")
    )

    assert lm_dir != mm_dir
    assert "NorESM3-LM" in lm_dir.name


def test_validation_site_data_carries_realm_ownership_categories():
    """The HTML report receives cross-realm and mapping-error classifications."""
    data = build_site_data(
        [
            {
                "subset_id": "noresm_atmosChem_historical_mon",
                "mapped_elsewhere": [
                    {
                        "variable": "abs550bc_tavg-u-hxy-u",
                        "owner_realms": ["aerosol"],
                        "found_in_output": True,
                        "files": ["abs550bc.nc"],
                    }
                ],
                "unmapped_requested_variables": ["ccldncl_tavg-u-hxy-ccl"],
                "expected_variables": [],
                "produced_variables": [],
            }
        ]
    )

    subset = data["subsets"][0]
    assert subset["mapped_elsewhere"][0]["found_in_output"] is True
    assert subset["unmapped_requested_variables"] == ["ccldncl_tavg-u-hxy-ccl"]
    mapped_variable = next(
        variable
        for variable in subset["variables"]
        if variable["name"] == "abs550bc_tavg-u-hxy-u"
    )
    assert mapped_variable["status"] == "mapped_elsewhere"
    assert mapped_variable["mapping_owner"] == ["aerosol"]
    assert mapped_variable["found_in_output"] is True
    assert mapped_variable["output_files"] == ["abs550bc.nc"]


def test_html_renders_unmapped_section_once():
    """The overview must not duplicate the unmapped-variable issue list."""
    assert INDEX_HTML.count("No mapping exists for variable (") == 1
    assert INDEX_HTML.count("Mapped to another realm (") == 1


def test_html_overview_does_not_have_diag_pack_column():
    """Optional diagnostics stay visible without taking an overview column."""
    assert '"Missing", "AeroCom/COSP", "Status"' not in INDEX_HTML
    assert '"AeroCom/COSP": true' not in INDEX_HTML


def test_markdown_renders_unmapped_section_once(tmp_path):
    """Markdown summaries contain each mapping category only once."""
    report = {
        "scope": {
            "model": "noresm",
            "source_id": "NorESM3-LM",
            "realm": "atmos",
            "experiment": "historical",
            "frequency": "mon",
        },
        "counts": {
            "expected_variables": 1,
            "produced_variables": 0,
            "variables_with_log_errors": 0,
            "missing_variables": 0,
            "missing_with_absent_source_fields": 0,
            "mapped_elsewhere": 0,
            "mapped_elsewhere_missing": 0,
            "unmapped_requested_variables": 1,
            "redundant_files": 0,
        },
        "variables_with_log_errors": [],
        "expected_but_not_produced": [],
        "missing_variable_diagnosis": [],
        "requires_diag_pack": [],
        "mapped_elsewhere": [],
        "unmapped_requested_variables": ["unmapped_var"],
        "redundant_files": [],
        "dimension_inventory": [],
    }
    output_path = tmp_path / "summary.md"

    validate_cmor_output.write_markdown_summary(report, output_path)
    text = output_path.read_text(encoding="utf-8")

    assert text.count("## No Mapping Exists For Variable") == 1
    assert text.count("## Variables Mapped to Another Realm") == 1


def test_validation_site_data_carries_diag_pack_requirements():
    """Optional diagnostic output has a distinct non-missing HTML status."""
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
            }
        ]
    )

    variable = data["subsets"][0]["variables"][0]
    assert variable["status"] == "requires_aerocom"
    assert variable["diagnostic_packs"] == ["aerocom"]
    assert variable["diagnostic_source_fields"] == ["DOD550"]


class _StubMapping:  # pylint: disable=too-few-public-methods
    """A mapping that reports source fields from a dict."""

    def __init__(self, fields):
        self._fields = fields

    def timeseries_source_vars(self, cmip_name, _freq=None):
        """Return the time-varying source fields for one variable."""
        return list(self._fields.get(cmip_name, []))


def test_load_diag_pack_fields_is_noresm_specific():
    """Only NorESM gets the optional diagnostic-package classification."""
    assert load_diag_pack_fields("cesm") == {}
    fields = load_diag_pack_fields("noresm")
    assert "DOD550" in fields["aerocom"]
    assert "CLDTOT_ISCCP" in fields["cosp"]


def test_classify_diag_pack_variables_defaults_to_requires_status():
    """A missing field from a disabled package is not a normal missing."""
    mapping = _StubMapping(
        {
            "aero": ["DOD550"],
            "cosp": ["CLDTOT_ISCCP"],
            "ordinary": ["TREFHT"],
        }
    )
    pack_fields = {
        "aerocom": {"DOD550"},
        "cosp": {"CLDTOT_ISCCP"},
    }

    classified = classify_diag_pack_variables(
        ["aero", "cosp", "ordinary"], mapping, "mon", pack_fields, set()
    )

    assert [(item["variable"], item["status"]) for item in classified] == [
        ("aero", "requires_aerocom"),
        ("cosp", "requires_cosp"),
    ]


def test_classify_diag_pack_variables_restores_enabled_packages_to_missing():
    """Enabled packages use ordinary missing-variable validation."""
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

    classified = classify_diag_pack_variables(
        ["aero", "cosp", "both"],
        mapping,
        "mon",
        pack_fields,
        {"aerocom", "cosp"},
    )
    assert classified == []

    partially_disabled = classify_diag_pack_variables(
        ["both"], mapping, "mon", pack_fields, {"aerocom"}
    )
    assert partially_disabled == [
        {
            "variable": "both",
            "status": "requires_cosp",
            "packs": ["aerocom", "cosp"],
            "disabled_packs": ["cosp"],
            "source_fields": ["DOD550", "CLDTOT_ISCCP"],
        }
    ]


def test_build_report_excludes_diag_pack_variables_from_missing(tmp_path):
    """Diagnostic-pack requirements neither count nor read as missing."""
    requires_diag_pack = [
        {
            "variable": "od550aer_tavg-u-hxy-u",
            "status": "requires_aerocom",
            "packs": ["aerocom"],
            "disabled_packs": ["aerocom"],
            "source_fields": ["DOD550"],
        }
    ]
    report = validate_cmor_output.build_report(
        args=SimpleNamespace(
            model="noresm",
            source_id="NorESM3-LM",
            realm="aerosol",
            experiment="piControl",
            frequency="mon",
            ensemble_member=None,
            root_output_path=str(tmp_path),
            cam_diag_pack=[],
        ),
        yaml_path=tmp_path / "mapping.yaml",
        expected_variables=["tas_hxy", "od550aer_tavg-u-hxy-u"],
        log_records={},
        produced_files={},
        dimension_inventory=[],
        inspection_errors=[],
        plot_outputs={"timeseries": {}, "maps": {}, "zonal": {}},
        variable_provenance={},
        mapped_elsewhere=[],
        unmapped_requested_variables=[],
        missing_variable_diagnosis=[],
        requires_diag_pack=requires_diag_pack,
    )

    assert report["expected_but_not_produced"] == ["tas_hxy"]
    assert report["counts"]["missing_variables"] == 1
    assert report["counts"]["requires_diag_pack"] == 1
    assert report["counts"]["requires_aerocom"] == 1


def test_build_report_keeps_diag_pack_log_errors_as_errors(tmp_path):
    """A CMOR failure is actionable even when its source is optional."""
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
            cam_diag_pack=[],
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


def test_resolve_timeseries_dir_finds_the_directory_beside_the_output_tree(tmp_path):
    """timeseries/<realm> is a sibling of the cmor/ directory."""
    (tmp_path / "timeseries" / "aerosol").mkdir(parents=True)
    (tmp_path / "cmor").mkdir()

    found = resolve_timeseries_dir(tmp_path / "cmor", "aerosol")

    assert found == (tmp_path / "timeseries" / "aerosol").resolve()


def test_resolve_timeseries_dir_returns_none_when_there_is_no_directory(tmp_path):
    """A run without time series on disk gives no directory to check."""
    assert resolve_timeseries_dir(tmp_path / "cmor", "aerosol") is None


def test_diagnose_missing_variables_names_the_absent_source_field(tmp_path):
    """od550aer needs DOD550 and DAYFOC, and only DAYFOC is on disk."""
    (tmp_path / "case.cam.h0.DAYFOC.185001-185912.nc").touch()
    mapping = _StubMapping({"od550aer_tavg-u-hxy-u": ["DOD550", "DAYFOC"]})

    diagnosis = diagnose_missing_variables(
        ["od550aer_tavg-u-hxy-u"], mapping, tmp_path, "noresm", "aerosol", "mon"
    )

    assert diagnosis[0]["fields_absent"] == ["DOD550"]
    assert "DOD550" in diagnosis[0]["reason"]


def test_diagnose_missing_variables_points_at_the_step_log_when_nothing_is_absent(
    tmp_path,
):
    """A variable whose fields all arrived failed somewhere CMOR records."""
    (tmp_path / "case.cam.h0a.DOD550.185001-185912.nc").touch()
    mapping = _StubMapping({"od550aer_tavg-u-hxy-u": ["DOD550"]})

    diagnosis = diagnose_missing_variables(
        ["od550aer_tavg-u-hxy-u"], mapping, tmp_path, "noresm", "aerosol", "mon"
    )

    assert diagnosis[0]["fields_absent"] == []
    assert diagnosis[0]["fields_in_other_history_files"] == []
    assert "step log" in diagnosis[0]["reason"]


@pytest.mark.parametrize("history_stream", ["cam.h0", "cam.h1"])
def test_diagnose_missing_variables_separates_fields_on_another_history_file(
    tmp_path, history_stream
):
    """A field written only to another history tape is not an absent field."""
    (tmp_path / f"case.{history_stream}.DOD550.185001-185912.nc").touch()
    mapping = _StubMapping({"od550aer_tavg-u-hxy-u": ["DOD550"]})

    diagnosis = diagnose_missing_variables(
        ["od550aer_tavg-u-hxy-u"], mapping, tmp_path, "noresm", "aerosol", "mon"
    )

    assert diagnosis[0]["fields_absent"] == []
    assert diagnosis[0]["fields_in_other_history_files"] == ["DOD550"]
    assert "cam.h0a history files" in diagnosis[0]["reason"]
