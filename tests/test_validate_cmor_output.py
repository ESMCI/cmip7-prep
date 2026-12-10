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
    _open_variable_timeseries,
    _plot_files,
    _plot_times,
    collect_log_records,
    create_plots,
    diagnose_missing_variables,
    parse_log_variable,
    resolve_cmip_root,
    resolve_timeseries_dir,
    scan_output_tree,
    select_produced_files,
    summarize_dimension_inventory,
)
from build_validation_html import (
    build_site_data,
    collect_reports,
    collect_run_reports,
    problem_counts,
)
from run_reference_case import missing_variables_from_reports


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
    assert report["plot_years"] is None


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


def test_targeted_validation_preserves_full_report_for_missing_only(
    tmp_path, monkeypatch
):
    """Repairing one variable cannot erase another from the full report."""
    first = "mmrbc_tavg-h2m-hxy-u"
    second = "mmrdust_tavg-h2m-hxy-u"
    cmip_root = tmp_path / "CMIP7"
    (cmip_root / "CMIP").mkdir(parents=True)
    monkeypatch.setattr(
        validate_cmor_output, "get_requested_variables", lambda *_: [first, second]
    )
    arguments = [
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
    ]
    monkeypatch.setattr(sys, "argv", arguments)
    assert validate_cmor_output.main() == 0

    report = tmp_path / "validation_reports" / "noresm_NorESM3-LM_aerosol_piControl_mon"
    full_summary = (report / "validation_summary.json").read_text(encoding="utf-8")
    assert missing_variables_from_reports(
        tmp_path, "noresm", "NorESM3-LM", "piControl", ["aerosol"], ["mon"]
    ) == {"mon": [first, second]}

    output = (
        cmip_root
        / "CMIP/NCC/NorESM3-LM/piControl/r1i1p1f1/glb/mon"
        / "mmrbc/tavg-h2m-hxy-u/gr/produced.nc"
    )
    output.parent.mkdir(parents=True)
    xr.Dataset({"mmrbc": (("time",), [1.0])}).to_netcdf(output)
    monkeypatch.setattr(sys, "argv", arguments + ["--variables", first])
    assert validate_cmor_output.main() == 0

    targeted = report.parent / "targeted" / report.name
    targeted_summary = json.loads(
        (targeted / "validation_summary.json").read_text(encoding="utf-8")
    )
    assert targeted_summary["produced_variables"] == [first]
    assert targeted_summary["expected_but_not_produced"] == []
    assert (report / "validation_summary.json").read_text(
        encoding="utf-8"
    ) == full_summary
    assert missing_variables_from_reports(
        tmp_path, "noresm", "NorESM3-LM", "piControl", ["aerosol"], ["mon"]
    ) == {"mon": [first, second]}

    monkeypatch.setattr(sys, "argv", arguments)
    assert validate_cmor_output.main() == 0
    assert missing_variables_from_reports(
        tmp_path, "noresm", "NorESM3-LM", "piControl", ["aerosol"], ["mon"]
    ) == {"mon": [second]}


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


def test_run_reports_are_collected_earliest_period_first(tmp_path):
    """Years 51-100 follow years 1-50, which sorting by file name would not give."""
    for period in ("101-150", "1-50", "51-100"):
        (tmp_path / f"run_report_{period}.json").write_text(
            json.dumps({"period": period, "steps": [{"key": "cmor-atmos-mon"}]})
        )
    (tmp_path / "run_report_151-200.json").write_text("not json")

    runs = collect_run_reports(tmp_path)

    assert [run["period"] for run in runs] == ["1-50", "51-100", "101-150"]


def test_each_missing_variable_is_counted_under_one_cause():
    """A variable CMOR failed on is a CMOR error, not also a missing variable."""
    report = {
        "variables_with_log_errors": ["a"],
        "expected_but_not_produced": ["a", "b", "c", "d", "e"],
        "missing_variable_diagnosis": [
            {"variable": "a", "include_patterns": ["h0"], "fields_absent": ["A"]},
            {"variable": "b", "include_patterns": ["h0"], "fields_absent": ["B"]},
            {
                "variable": "c",
                "include_patterns": ["h0"],
                "fields_absent": [],
                "fields_in_other_history_files": ["C"],
            },
            {
                "variable": "d",
                "include_patterns": ["h0"],
                "fields_absent": [],
                "source_model_vars": ["D"],
            },
            {"variable": "e", "include_patterns": []},
        ],
        "mapped_elsewhere": [{"variable": "f", "found_in_output": False}],
    }

    assert problem_counts(report) == {
        "cmor_error": 1,
        "field_absent": 1,
        "other_stream": 1,
        "step_log": 1,
        "no_stream": 1,
        "absent_from_other_realm": 1,
    }


def test_a_subset_without_problems_has_no_counts():
    """The Run view then says the subset has no problems."""
    assert not problem_counts(
        {"expected_variables": ["a"], "produced_variables": ["a"]}
    )


def test_validation_site_data_carries_the_run_reports():
    """The Run view of the page is drawn from them."""
    run = {"period": "1-50", "steps": [{"key": "cmor-atmos-mon", "seconds": 12.0}]}

    assert build_site_data([], [run])["runs"] == [run]
    assert build_site_data([])["runs"] == []


class _StubMapping:  # pylint: disable=too-few-public-methods
    """A mapping that reports source fields from a dict."""

    def __init__(self, fields):
        self._fields = fields

    def timeseries_source_vars(self, cmip_name, _freq=None):
        """Return the time-varying source fields for one variable."""
        return list(self._fields.get(cmip_name, []))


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


def _yearly_series(years):
    """A variable with one value a year, equal to the year."""
    cftime = pytest.importorskip("cftime")
    times = [cftime.datetime(year, 7, 1, calendar="noleap") for year in years]
    return xr.DataArray(
        np.array(years, dtype="f8"), dims="time", coords={"time": times}, name="tas"
    )


def test_plot_times_keeps_only_the_years_asked_for():
    """A plot of years 9 to 12 holds those four years."""
    chosen = _plot_times(_yearly_series(range(1, 21)), (9, 12))
    assert chosen.values.tolist() == [9.0, 10.0, 11.0, 12.0]


def test_plot_times_keeps_every_year_by_default():
    """Without years to plot, the variable is passed through."""
    series = _yearly_series(range(1, 21))
    assert _plot_times(series, None) is series


def test_plot_times_says_when_no_time_falls_in_the_years():
    """An empty selection would give an empty plot."""
    with pytest.raises(ValueError, match="years 41-50"):
        _plot_times(_yearly_series(range(1, 21)), (41, 50))


def test_plot_files_leaves_out_the_files_of_other_years(tmp_path):
    """Only the decade holding year 15 is opened."""
    first = tmp_path / "tas_Amon_NorESM3-LM_piControl_r1i1p1f1_gn_000101-001012.nc"
    second = tmp_path / "tas_Amon_NorESM3-LM_piControl_r1i1p1f1_gn_001101-002012.nc"
    assert _plot_files([first, second], (15, 15)) == [second]
    assert _plot_files([first, second], None) == [first, second]


def test_plot_files_says_when_no_file_holds_the_years(tmp_path):
    """The message names the year, since the caller logs it."""
    first = tmp_path / "tas_Amon_NorESM3-LM_piControl_r1i1p1f1_gn_000101-001012.nc"
    with pytest.raises(ValueError, match="year 15"):
        _plot_files([first], (15, 15))


def test_a_time_series_plot_reads_only_the_years_asked_for(tmp_path):
    """Years 9 to 12 come from two files, and the others are left out."""
    pytest.importorskip("dask")
    paths = []
    for years, period in ((range(1, 11), "0001-0010"), (range(11, 21), "0011-0020")):
        path = tmp_path / f"tas_Ayr_NorESM3-LM_piControl_r1i1p1f1_gn_{period}.nc"
        _yearly_series(years).to_dataset().to_netcdf(path)
        paths.append(path)

    series = _open_variable_timeseries(paths, "tas", (9, 12))

    assert series.values.tolist() == [9.0, 10.0, 11.0, 12.0]


def _produced_yearly_files(tmp_path, names):
    """Write twenty years of each variable in two files, and return them by brand."""
    produced = {}
    for name in names:
        paths = []
        for years, period in (
            (range(1, 11), "0001-0010"),
            (range(11, 21), "0011-0020"),
        ):
            path = tmp_path / f"{name}_Ayr_NorESM3-LM_piControl_r1i1p1f1_gn_{period}.nc"
            _yearly_series(years).rename(name).to_dataset().to_netcdf(path)
            paths.append(path)
        produced[f"{name}_tavg-u-hm-u"] = paths
    return produced


@pytest.mark.parametrize("workers", [1, 2])
def test_plots_are_the_same_whatever_the_number_of_workers(tmp_path, workers):
    """Each variable gets its time series, filed in variable order."""
    pytest.importorskip("dask")
    pytest.importorskip("matplotlib")
    produced = _produced_yearly_files(tmp_path, ["tas", "pr", "hus"])

    plots = create_plots(
        produced, tmp_path, 120, ["timeseries", "maps", "zonal"], (9, 12), workers
    )

    assert list(plots["timeseries"]) == sorted(produced)
    for variable, path in plots["timeseries"].items():
        assert Path(path) == tmp_path / f"timeseries_{variable}.png"
        assert Path(path).is_file()
    # A series of global means has no map and no levels.
    assert plots["maps"] == {} and plots["zonal"] == {}


def test_a_plot_that_fails_is_left_out_and_logged(tmp_path, caplog):
    """Years the output lacks give a warning and no plot, not an exception."""
    pytest.importorskip("dask")
    pytest.importorskip("matplotlib")
    produced = _produced_yearly_files(tmp_path, ["tas"])

    with caplog.at_level("WARNING", logger="cmip7_prep.validate_cmor_output"):
        plots = create_plots(produced, tmp_path, 120, ["timeseries"], (41, 50))

    assert plots == {"timeseries": {}, "maps": {}, "zonal": {}}
    assert "Could not plot time series for tas_tavg-u-hm-u" in caplog.text


def test_max_plots_limits_the_variables_plotted(tmp_path):
    """The first variables in name order are the ones plotted."""
    pytest.importorskip("dask")
    pytest.importorskip("matplotlib")
    produced = _produced_yearly_files(tmp_path, ["tas", "pr", "hus"])

    plots = create_plots(produced, tmp_path, 2, ["timeseries"])

    assert list(plots["timeseries"]) == ["hus_tavg-u-hm-u", "pr_tavg-u-hm-u"]


def test_validation_site_data_carries_the_years_plotted():
    """The page says which years the plots of a subset cover."""
    subset = {
        "subset_id": "noresm_atmos_piControl_mon",
        "expected_variables": [],
        "produced_variables": [],
    }
    data = build_site_data([dict(subset, plot_years=[296, 300]), subset])

    assert data["subsets"][0]["plot_years"] == [296, 300]
    assert data["subsets"][1]["plot_years"] is None
