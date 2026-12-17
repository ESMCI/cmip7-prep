"""Tests for CMOR driver processing and result handling."""

import os
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
# pylint: disable=wrong-import-position
import cmor_driver
from cmor_driver import (
    _attempted_variable_count,
    _cmor_exit_code,
    _job_name,
    _job_variable_name,
)
from cmip7_prep import cmor_utils
from cmip7_prep.cmor_writer import cice_horizontal_coords
from cmip7_prep.mapping_ownership import MappingOwnership
from cmip7_prep.step_exit import NOTHING_TO_WRITE
from cmip7_prep.variable_ref import VariableRef
from tests.test_cice_staggered_coords import _cice_dataset


@pytest.fixture(name="cmor_session")
def _cmor_session(monkeypatch, tmp_path):
    """Capture the metadata passed to CMOR without writing files."""
    session = MagicMock()
    session.return_value.__enter__.return_value.write_variable.return_value = (
        tmp_path / "output.nc"
    )
    monkeypatch.setattr(cmor_driver, "CmorSession", session)
    monkeypatch.setattr(cmor_driver, "set_cur_dataset_attribute", MagicMock())
    monkeypatch.setattr(cmor_utils, "_load_controlled_vocabulary", lambda _: {})
    return session


@pytest.mark.parametrize("resolution", ["NorESM3-LM", "NorESM3-MM"])
@pytest.mark.parametrize(
    "source,branding,point,label",
    [("siu", "si", "U", "g206"), ("siconc", "u", "T", "g202")],
)
def test_native_seaice_label_matches_geometry(
    monkeypatch, tmp_path, cmor_session, resolution, source, branding, point, label
):  # pylint: disable=too-many-positional-arguments
    """Use the source grid even if realization drops decoded coordinates metadata."""
    native = _cice_dataset()
    native[source].encoding["coordinates"] = native[source].attrs.pop("coordinates")
    field = native[source].copy(deep=False)
    field.encoding = {}
    name = f"{source}_tavg-u-hxy-{branding}"
    mapping = SimpleNamespace(
        get_cfg=lambda _: {"grids": ["gn"]},
        realize_all=MagicMock(return_value=[(field, {"raw_variables": [source]})]),
    )
    variable = VariableRef.from_data_request(
        SimpleNamespace(branded_variable_name=name, physical_parameter=source)
    )
    monkeypatch.setattr(
        cmor_driver,
        "open_native_for_cmip_vars",
        MagicMock(return_value=(native, [name])),
    )

    results = cmor_driver.process_one_var(
        variable,
        mapping,
        [],
        tmp_path,
        tmp_path,
        "tnx1v4",
        resolution,
        "noresm",
        realm="seaIce",
        experiment="piControl",
        data_version="v20261216",
    )

    assert results[-1] == (name, "ok")
    assert cmor_session.call_args.kwargs["dataset_attrs"]["grid_label"] == label
    writer = cmor_session.return_value.__enter__.return_value
    written = writer.write_variable.call_args.args[0]
    lat, lon = cice_horizontal_coords(written, written[name])
    assert lat is not None and lon is not None
    assert (lat.name, lon.name) == (f"{point}LAT", f"{point}LON")


@pytest.mark.parametrize(
    "resolution,ice_sheet,source,xy_dims,label",
    [
        ("NorESM3-LM", "gris", "xvelsurf", ("y0", "x0"), "g193"),
        ("NorESM3-MM", "gris", "yvelsurf", ("y0", "x0"), "g193"),
        ("NorESM3-LM", "gris", "litemptop", ("y1", "x1"), "g194"),
        ("NorESM3-LM", "ais", "xvelsurf", ("y0", "x0"), "g194"),
    ],
)
def test_native_landice_grid_label(
    monkeypatch, tmp_path, cmor_session, resolution, ice_sheet, source, xy_dims, label
):  # pylint: disable=too-many-positional-arguments
    """Only Greenland velocity output uses the Greenland velocity-grid code."""
    name = f"{source}_tavg-u-hxy-is"
    variable = VariableRef.from_data_request(
        SimpleNamespace(branded_variable_name=name, physical_parameter=source)
    )
    mapping = SimpleNamespace(get_cfg=lambda _: {"grids": ["gn"]})
    prepared = {name: SimpleNamespace(dims=("time", *xy_dims))}
    monkeypatch.setattr(
        cmor_driver,
        "open_native_for_cmip_vars",
        MagicMock(return_value=(SimpleNamespace(variables={}), [name])),
    )
    monkeypatch.setattr(
        cmor_driver,
        "_prepare_native",
        MagicMock(return_value=([(prepared, {})], "native grid")),
    )

    results = cmor_driver.process_one_var(
        variable,
        mapping,
        [],
        tmp_path,
        tmp_path,
        "custom",
        resolution,
        "noresm",
        realm="landIce",
        frequency="yr",
        ice_sheet=ice_sheet,
        experiment="esm-piControl",
        data_version="v20261216",
    )

    assert results[-1] == (name, "ok")
    assert cmor_session.call_args.kwargs["dataset_attrs"]["grid_label"] == label


@pytest.mark.parametrize(
    "ownership,expected",
    [
        (MappingOwnership(set(), {}, {"unmapped"}), NOTHING_TO_WRITE),
        (MappingOwnership(set(), {"elsewhere": ("land",)}, set()), 0),
        (
            MappingOwnership(set(), {"elsewhere": ("land",)}, {"unmapped"}),
            NOTHING_TO_WRITE,
        ),
    ],
)
def test_no_owned_variables_are_not_treated_as_write_failures(ownership, expected):
    """Unmapped requests return no-work unless every request belongs elsewhere."""
    assert _cmor_exit_code([], [], ownership) == expected


def test_owned_variable_with_no_output_still_fails():
    """An eligible variable that was attempted but produced nothing is fatal."""
    ownership = MappingOwnership({"owned"}, {}, {"unmapped"})
    assert _cmor_exit_code([object()], [], ownership) == 1


def test_any_written_variable_succeeds():
    """A successful write keeps the run successful despite other diagnostics."""
    ownership = MappingOwnership({"written"}, {}, {"unmapped"})
    assert _cmor_exit_code([object()], ["written"], ownership) == 0


def test_year_windows_count_as_one_attempted_variable():
    """Multiple failed jobs for one variable count once in the summary."""
    variable = VariableRef.from_data_request(
        SimpleNamespace(branded_variable_name="tas_tavg-u-hxy-u")
    )
    jobs = [
        {"cmip_var": variable, "window": (1, 1)},
        {"cmip_var": variable, "window": (2, 2)},
    ]

    assert _attempted_variable_count([job["cmip_var"] for job in jobs]) == 1
    assert _job_variable_name(variable) == "tas_tavg-u-hxy-u"
    assert _job_name(jobs[0]) == "tas_tavg-u-hxy-u years 1-1"
    assert _job_name(jobs[1]) == "tas_tavg-u-hxy-u years 2-2"
