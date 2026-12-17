#!/usr/bin/env python3

"""Quick-check validation for CMORized CMIP7 output trees.

This script validates a selected CMIP7 output subset after ``cmor_driver.py``
has run. It reports:

* variables with CMOR log errors
* variables expected for the selected subset that were not produced
* requested variables mapped to another realm or unmapped
* dimension inventory for variables that were produced
* files whose period another file of the same variable already covers

It can also optionally create:

* composite mean time-series plots for produced variables
* per-variable time-mean maps where the data are on plottable lat/lon grids
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import multiprocessing
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import xarray as xr
import yaml

from cmip7_prep.step_exit import (
    COULD_NOT_RUN,
    RAN_AND_FOUND_PROBLEMS,
    RAN_AND_PASSED,
)
from cmip7_prep.include_patterns import patterns_for_variable
from cmip7_prep.mapping_compat import expand_entry, packaged_mapping_resource
from cmip7_prep.mapping_compat import Mapping
from cmip7_prep.mapping_ownership import (
    MappingOwnership,
    classify_mapping_ownership,
    load_mapping_catalog,
    mapping_owners,
)
from cmip7_prep.output_files import files_in_years, redundant_pairs
from cmip7_prep.pipeline import _filename_contains_var
from cmip7_prep.time_windows import select_years, year_range
from cmip7_prep.worker_lifetime import die_with_parent
from cmip7_prep.cli.cmor_driver import REALM_YAML_MAP, _peak_worker_memory_gb

logger = logging.getLogger("cmip7_prep.validate_cmor_output")

MODEL_NAMING_MAPS = {
    "noresm": ("NCC", ("NorESM3-LM", "NorESM3-MM")),
    "cesm": ("NCAR", ("CESM3",)),
}

CANONICAL_REALM_MAP = {
    "aerosol": "atmos",
    "atmosChem": "atmos",
    "ocnBgchem": "ocean",
}

# A CMOR log is named for the variable, region and frequency it holds, and for
# the window of years as well when the run was given one.
#     cmor_ta_tavg-p19-hxy-air_glb_mon_1-10.log
#     cmor_ta_tavg-p19-hxy-air_glb_mon.log
LOG_NAME_RE = re.compile(
    r"^cmor_(?P<variable>.+?)_(?:glb|nh|sh)"
    r"_(?P<frequency>[A-Za-z0-9]+)(?:_-?\d+--?\d+)?\.log$"
)
LOG_ERROR_RE = re.compile(r"Error: ", re.IGNORECASE)
LOG_SUCCESS_RE = re.compile(r"\b(success|complete(?:d)?|finished)\b", re.IGNORECASE)


@dataclass
class LogRecord:
    """A parsed record for one CMOR log file."""

    variable: str
    path: str
    has_error: bool
    has_success_marker: bool
    error_lines: list[str]


@dataclass
class ProducedFileRecord:
    """Inventory record for one produced CMOR file."""

    variable: str
    consortium: str
    model: str
    experiment: str
    ensemble_member: str
    region: str
    frequency: str
    dimension_folder: str
    grid_type: str
    file_path: str
    data_var: str
    dims: list[str]
    sizes: dict[str, int]


def _plot_years_argument(text: str) -> tuple[int, int]:
    """Read --plot-years, and word a bad value for argparse."""
    try:
        return year_range(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Quick-check validation for CMIP7 CMOR output trees"
    )
    parser.add_argument(
        "--model",
        choices=sorted(REALM_YAML_MAP),
        required=True,
        help="Model whose CMIP7 output should be validated",
    )
    parser.add_argument(
        "--source-id",
        choices=sorted(
            source_id
            for _, source_ids in MODEL_NAMING_MAPS.values()
            for source_id in source_ids
        ),
        required=True,
        help=(
            "Exact CMIP source_id directory to validate; keeps runs at "
            "different resolutions separate"
        ),
    )
    parser.add_argument(
        "--realm",
        choices=[
            "atmos",
            "aerosol",
            "atmosChem",
            "land",
            "landIce",
            "ocean",
            "ocnBgchem",
            "seaIce",
        ],
        required=True,
        help="Realm to validate; aerosol/atmosChem map to atmos YAML, ocnBgchem maps to ocean YAML",
    )
    parser.add_argument(
        "--experiment",
        type=str,
        default="piControl",
        help="Experiment name to validate (Default piControl)",
    )
    parser.add_argument(
        "--frequency",
        choices=["mon", "day", "6hr", "3hr", "yr", "fx"],
        required=True,
        help="CMIP7 output frequency to validate",
    )
    parser.add_argument(
        "--root-output-path",
        required=True,
        help="Root output directory containing CMIP7/ and logs/",
    )
    parser.add_argument(
        "--ensemble-member",
        default=None,
        help="Optional ensemble member filter",
    )
    parser.add_argument(
        "--custom-yaml",
        default=None,
        help="Optional custom YAML mapping file",
    )
    parser.add_argument(
        "--enforce-diag-pack",
        dest="enforce_diag_pack",
        nargs="+",
        choices=["aerocom", "cosp"],
        default=[],
        help=(
            "For NorESM, force one or both diagnostic packages to be validated as enabled"
            "regardless of GenTS time-series evidence. Inferred COSP/AeroCom state is used "
            "by default."
        ),
    )
    parser.add_argument(
        "--timeseries-dir",
        default=None,
        help=(
            "Directory of time series files the CMORization read. The default "
            "is timeseries/<realm> beside the CMIP7 output tree."
        ),
    )
    parser.add_argument(
        "--variables",
        nargs="*",
        default=None,
        help="Optional explicit list of branded variable names to validate",
    )
    parser.add_argument(
        "--report-dir",
        default=None,
        help=(
            "Directory for validation reports; defaults to "
            "<root-output-path>/validation_reports/<subset>, or "
            "validation_reports/targeted/<subset> when --variables is used"
        ),
    )
    parser.add_argument(
        "--plot-timeseries",
        action="store_true",
        help="Create composite mean time-series plots for produced variables",
    )
    parser.add_argument(
        "--plot-maps",
        action="store_true",
        help="Create per-variable time-mean maps where possible, plus "
        "zonal-mean sections for variables with a vertical dimension",
    )
    parser.add_argument(
        "--plot-dir",
        default=None,
        help="Output directory for plot files; defaults to <report-dir>/plots",
    )
    parser.add_argument(
        "--max-plots",
        type=int,
        default=120,
        help="Maximum number of variables to plot per plot mode",
    )
    parser.add_argument(
        "--plot-workers",
        type=int,
        default=1,
        metavar="N",
        help=(
            "Worker processes for plotting. Each draws the plots of one "
            "variable at a time (default: 1, which plots in this process)"
        ),
    )
    parser.add_argument(
        "--plot-years",
        type=_plot_years_argument,
        default=None,
        metavar="FIRST:LAST",
        help=(
            "Plot only these years, for example 296:300. A plot then reads "
            "those years and not every year in the output. The default is "
            "every year. The rest of validation covers every year either way."
        ),
    )
    parser.add_argument(
        "--html",
        action="store_true",
        help="Rebuild the static HTML interface covering all validation subsets",
    )
    parser.add_argument(
        "--html-dir",
        default=None,
        help="Directory for the HTML interface (implies --html); defaults to "
        "the validation reports directory. When it differs, plot images are "
        "copied in so the site is self-contained (e.g. for a www-served "
        "directory).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 if log errors, missing variables, or redundant "
        "files are found.  Requested variables that no YAML maps are listed in "
        "the report but do not fail the run.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level",
    )
    args = parser.parse_args()
    if args.plot_years and not (args.plot_timeseries or args.plot_maps):
        parser.error("--plot-years needs --plot-timeseries or --plot-maps")
    valid_source_ids = MODEL_NAMING_MAPS[args.model][1]
    if args.source_id not in valid_source_ids:
        parser.error(
            f"--source-id {args.source_id!r} is not valid for --model "
            f"{args.model!r}; choose from {', '.join(valid_source_ids)}"
        )
    return args


def canonical_realm(realm: str) -> str:
    """Return the YAML realm corresponding to the requested realm."""
    return CANONICAL_REALM_MAP.get(realm, realm)


def _looks_like_cmip_root(path: Path) -> bool:
    """Check whether a directory holds CMIP-style activity subdirectories.

    A ``CMIP`` subdirectory is accepted on its own (even when still empty);
    other activities (e.g. ``AeroCom``) are recognized by containing a known
    institution directory.
    """
    if not path.is_dir():
        return False
    if (path / "CMIP").is_dir():
        return True
    institutions = {names[0] for names in MODEL_NAMING_MAPS.values()}
    return any(
        (activity / institution).is_dir()
        for activity in path.iterdir()
        if activity.is_dir()
        for institution in institutions
    )


def resolve_cmip_root(root_output_path: str | Path) -> Path:
    """Resolve the CMIP7 root directory from either a parent or direct path."""
    root = Path(root_output_path).expanduser().resolve()
    # The output root may be given as the CMIP7 directory itself, as its
    # parent, or as the parent of the DRS specification directory that the
    # controlled vocabulary puts above it (MIP-DRS7/CMIP7/...).
    tried = [root, root / "CMIP7"]
    tried += sorted(child / "CMIP7" for child in root.glob("*") if child.is_dir())
    for candidate in tried:
        if _looks_like_cmip_root(candidate):
            return candidate
    raise FileNotFoundError(
        f"Could not locate CMIP output under {root}. Expected activity and "
        f"institution directories under one of: "
        + ", ".join(str(path) for path in tried)
    )


def resolve_logs_dir(root_output_path: str | Path, cmip_root: Path) -> Path:
    """Resolve the logs directory adjacent to the CMIP7 output tree."""
    root = Path(root_output_path).expanduser().resolve()
    if (root / "logs").is_dir():
        return root / "logs"
    if (cmip_root.parent / "logs").is_dir():
        return cmip_root.parent / "logs"
    return root / "logs"


def default_report_dir(args: argparse.Namespace) -> Path:
    """Compute the default report directory for a validation subset."""
    root = Path(args.root_output_path).expanduser().resolve()
    subset = (
        f"{args.model}_{args.source_id}_{args.realm}_"
        f"{args.experiment}_{args.frequency}"
    )
    reports = root / "validation_reports"
    if getattr(args, "variables", None):
        reports /= "targeted"
    return reports / subset


def get_yaml_path(model: str, realm: str, custom_yaml: str | None) -> Path:
    """Resolve the YAML mapping path for the selected model/realm."""
    if custom_yaml:
        path = Path(custom_yaml).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

    model_yaml_map = REALM_YAML_MAP.get(model, {})
    # Prefer a realm-specific YAML (e.g. noresm aerosol) when one is defined;
    # otherwise fall back to the canonical realm (e.g. atmosChem -> atmos).
    yaml_name = model_yaml_map.get(realm) or model_yaml_map.get(canonical_realm(realm))
    if yaml_name is None:
        raise ValueError(f"No YAML mapping defined for model={model}, realm={realm}")
    with packaged_mapping_resource(yaml_name) as resource_path:
        return Path(resource_path)


def load_yaml_variables(yaml_path: Path) -> dict[str, dict[str, Any]]:
    """Load the variables block from a CMIP7 mapping YAML file."""
    with open(yaml_path, encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    variables = payload.get("variables")
    if not isinstance(variables, dict):
        raise ValueError(
            f"Unsupported YAML structure in {yaml_path}: expected top-level variables dict"
        )
    return variables


def get_requested_variables(
    realm: str,
    experiment: str,
    frequency: str,
) -> set[str] | None:
    """Query the CMIP7 data request, if the package is available."""
    try:
        from data_request_api.content import dump_transformation as dt
        from data_request_api.query import data_request as dr
    except ImportError:
        logger.warning(
            "data_request_api is not available; expected-variable filtering will use YAML only"
        )
        return None

    logger.info(
        "Querying data request for realm=%s experiment=%s frequency=%s",
        realm,
        experiment,
        frequency,
    )
    content_dic = dt.get_transformed_content()
    logger.debug(content_dic)
    data_request = dr.DataRequest.from_separated_inputs(**content_dic)
    try:
        cmip_vars = data_request.find_variables(
            skip_if_missing=False,
            operation="all",
            cmip7_frequency=frequency,
            modelling_realm=realm,
            experiment=experiment,
        )
    except ValueError as exc:
        logger.warning(
            "Data request query failed (%s); expected-variable filtering will use YAML only",
            exc,
        )
        return None
    return {var.branded_variable_name.name for var in cmip_vars}


def classify_validation_variables(
    candidate_names: set[str],
    owners: dict[str, tuple[str, ...]],
    realm: str,
    yaml_variables: dict[str, dict[str, Any]],
) -> tuple[MappingOwnership, list[str]]:
    """Classify candidate variables and identify those expected in this realm.

    Candidate names are classified using the model-wide mapping owners. A name
    is expected only if this realm is one of its owners and the name is present
    in this realm's YAML mapping. Other candidates remain categorized in the
    returned ownership result (for example, as mapped elsewhere or unmapped).

    Args:
        candidate_names: Branded variable names requested for validation.
        owners: Mapping from each variable name to its owning realm names.
        realm: Realm whose output is being validated.
        yaml_variables: Variables defined in this realm's mapping YAML.

    Returns:
        The ownership classification and a sorted list of variable names
        expected in this realm.
    """
    ownership = classify_mapping_ownership(candidate_names, owners, realm)
    expected_variables = sorted(ownership.owned_here & set(yaml_variables))
    return ownership, expected_variables


def select_produced_files(
    expected_variables: list[str], scanned_files: dict[str, list[Path]]
) -> dict[str, list[Path]]:
    """Keep scanned files for variables expected in this validation subset."""
    return {
        variable: scanned_files[variable]
        for variable in expected_variables
        if variable in scanned_files
    }


def relative_to_report(path: str | Path, report_dir: Path) -> str:
    """Return a path relative to the report dir, or unchanged if outside it."""
    try:
        return str(Path(path).relative_to(report_dir))
    except ValueError:
        return str(path)


def build_variable_provenance(
    yaml_variables: dict[str, dict[str, Any]],
    expected_variables: list[str],
) -> dict[str, dict[str, Any]]:
    """Extract per-variable source/mapping info from the YAML mapping entries."""
    provenance = {}
    for variable in expected_variables:
        entry = expand_entry(variable, yaml_variables.get(variable), [])
        if not isinstance(entry, dict):
            continue
        sources = entry.get("sources") or []
        provenance[variable] = {
            "source_model_vars": [
                source.get("model_var")
                for source in sources
                if isinstance(source, dict) and source.get("model_var")
            ],
            "formula": entry.get("formula"),
            "units": entry.get("units"),
            "regrid_method": entry.get("regrid_method"),
            "table": entry.get("table"),
            "levels": entry.get("levels"),
            "description": entry.get("description"),
        }
    return provenance


def load_diag_pack_fields(model: str) -> dict[str, set[str]]:
    """Load NorESM AeroCom/COSP fields used to infer package availability."""
    if model != "noresm":
        return {}

    with packaged_mapping_resource("noresm_aerocom_cosp.yaml") as resource_path:
        with open(resource_path, encoding="utf-8") as handle:
            payload = yaml.safe_load(handle) or {}

    if not isinstance(payload, dict):
        raise ValueError(
            f"Unsupported diagnostic-package YAML structure in {resource_path}"
        )

    pack_fields: dict[str, set[str]] = {}
    for package in ("aerocom", "cosp"):
        key = f"{package}_variables"
        fields = payload.get(key)
        if not isinstance(fields, list):
            raise ValueError(f"Diagnostic-package YAML field {key!r} must be a list")
        pack_fields[package] = {
            str(field) for field in fields if isinstance(field, (str, int, float))
        }
    return pack_fields


def detect_diag_pack_fields(
    timeseries_dir: str | Path | None,
    pack_fields: dict[str, set[str]],
) -> dict[str, set[str]]:
    """Match full package field lists against GenTS time-series filenames."""
    detected = {package: set() for package in pack_fields}
    if timeseries_dir is None:
        return detected

    directory = Path(timeseries_dir).expanduser()
    if not directory.is_dir():
        return detected

    file_names = [path.name for path in directory.glob("*.nc") if path.is_file()]
    for package, fields in pack_fields.items():
        detected[package] = {
            field
            for field in fields
            if any(_filename_contains_var(name, field) for name in file_names)
        }
    return detected


def resolve_diag_pack_states(
    model: str | Path | dict[str, set[str]] = "noresm",
    timeseries_dir: str | Path | dict[str, set[str]] | None = None,
    pack_fields: dict[str, set[str]] | set[str] | Sequence[str] | None = None,
    enforced_packs: set[str] | Sequence[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Resolve NorESM AeroCom/COSP state and evidence independently."""
    # Accept either the explicit API (model, directory, fields, enforced) or
    # the convenient (directory, fields, enforced) form used by small callers.
    if isinstance(model, dict) and isinstance(timeseries_dir, (str, Path)):
        supplied_fields = model
        supplied_timeseries = timeseries_dir
        supplied_enforced = (
            pack_fields
            if isinstance(pack_fields, (set, list, tuple))
            else enforced_packs
        )
        model = "noresm"
        timeseries_dir = supplied_timeseries
        pack_fields = supplied_fields
        enforced_packs = supplied_enforced
    elif isinstance(model, (str, Path)) and model not in {"noresm", "cesm"}:
        supplied_timeseries = model
        supplied_fields = (
            timeseries_dir if isinstance(timeseries_dir, dict) else pack_fields
        )
        supplied_enforced = (
            pack_fields
            if isinstance(pack_fields, (set, list, tuple))
            else enforced_packs
        )
        model = "noresm"
        timeseries_dir = supplied_timeseries
        pack_fields = supplied_fields
        enforced_packs = supplied_enforced

    if not isinstance(pack_fields, dict):
        pack_fields = {}
    if model != "noresm" or not pack_fields:
        return {}

    enforced = set(enforced_packs or ())
    detected = detect_diag_pack_fields(timeseries_dir, pack_fields)
    states: dict[str, dict[str, Any]] = {}
    for package in ("aerocom", "cosp"):
        if package not in pack_fields:
            continue
        fields = sorted(detected[package])
        if package in enforced:
            states[package] = {
                "status": "on",
                "mode": "enforced",
                "detected_fields": fields,
                "source": "--enforce-diag-pack",
            }
        else:
            states[package] = {
                "status": "on" if fields else "off",
                "mode": "inferred",
                "detected_fields": fields,
                "source": "GenTS time series",
            }
    return states


# Descriptive aliases keep the resolution API easy to discover.
resolve_diag_packs = resolve_diag_pack_states
resolve_diag_pack_statuses = resolve_diag_pack_states


def classify_diag_pack_variables(
    missing_variables: list[str],
    mapping: Mapping,
    frequency: str,
    pack_fields: dict[str, set[str]],
    active_packs: set[str] | Sequence[str] | dict[str, dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Classify missing variables whose all relevant diagnostic packages are off."""
    if isinstance(active_packs, dict):
        active = {
            package
            for package, state in active_packs.items()
            if isinstance(state, dict) and state.get("status") == "on"
        }
    else:
        active = set(active_packs or ())

    classified: list[dict[str, Any]] = []
    for variable in sorted(set(missing_variables)):
        source_fields = list(mapping.timeseries_source_vars(variable, frequency))
        relevant = [
            package
            for package in ("aerocom", "cosp")
            if package in pack_fields
            and set(source_fields).intersection(pack_fields[package])
        ]
        if not relevant:
            continue

        disabled = [package for package in relevant if package not in active]
        if disabled and len(disabled) == len(relevant):
            classified.append(
                {
                    "variable": variable,
                    "status": f"requires_{disabled[0]}",
                    "packs": relevant,
                    "disabled_packs": disabled,
                    "source_fields": source_fields,
                }
            )
    return classified


def resolve_timeseries_dir(
    root_output_path: str | Path, realm: str, override: str | None = None
) -> Path | None:
    """Resolve the directory of time series files the CMORization read."""
    if override:
        candidate = Path(override).expanduser().resolve()
        return candidate if candidate.is_dir() else None
    root = Path(root_output_path).expanduser().resolve()
    # run_reference_case.py writes timeseries/ and cmor/ side by side under its
    # --outdir, and --root-output-path is that cmor/ directory.
    candidates = (root.parent / "timeseries" / realm, root / "timeseries" / realm)
    return next((path for path in candidates if path.is_dir()), None)


def diagnose_missing_variables(
    missing_variables: list[str],
    mapping: Mapping,
    timeseries_dir: Path,
    model: str,
    realm: str,
    frequency: str,
) -> list[dict[str, Any]]:
    """Say which source field stopped each variable that was not written.

    cmor_driver.py reads a variable from the time series files whose name holds
    one of its source fields as a dot-delimited token, such as '.DOD550.', and
    only from the history files its sampling is written to. A variable with no
    such file is skipped before CMOR starts and leaves no CMOR log, so the
    reason is recorded here rather than read back from one.
    """
    file_names = [path.name for path in timeseries_dir.glob("*.nc")]
    diagnosis = []
    for variable in missing_variables:
        fields = mapping.timeseries_source_vars(variable, frequency)
        try:
            include_patterns = patterns_for_variable(model, realm, frequency, variable)
            no_pattern_reason = None
        except ValueError as exc:
            include_patterns = []
            no_pattern_reason = str(exc)
        absent = []
        other_history_files = []
        for field in fields:
            matches = [
                name for name in file_names if _filename_contains_var(name, field)
            ]
            if not matches:
                absent.append(field)
            elif include_patterns and not any(
                pattern in name for name in matches for pattern in include_patterns
            ):
                other_history_files.append(field)
        diagnosis.append(
            {
                "variable": variable,
                "source_model_vars": fields,
                "include_patterns": include_patterns,
                "fields_absent": absent,
                "fields_in_other_history_files": other_history_files,
                "reason": _missing_variable_reason(
                    fields,
                    absent,
                    other_history_files,
                    include_patterns,
                    no_pattern_reason,
                ),
            }
        )
    return diagnosis


def _missing_variable_reason(
    fields: list[str],
    absent: list[str],
    other_history_files: list[str],
    include_patterns: list[str],
    no_pattern_reason: str | None,
) -> str:
    """Word the reason one variable was not written."""
    if no_pattern_reason:
        return f"No history file is declared for this variable: {no_pattern_reason}"
    if absent:
        return (
            f"The time series holds no {', '.join(absent)}, so this variable "
            "could not be computed."
        )
    if other_history_files:
        return (
            f"{', '.join(other_history_files)} is in the time series, but not "
            f"in the {', '.join(include_patterns)} history files this variable "
            "is read from."
        )
    if not fields:
        return "The mapping names no time-varying source field."
    return (
        "Every source field is in the time series, so this variable failed "
        "later. The reason is in the cmor_driver.py step log."
    )


def parse_log_name(log_path: Path) -> tuple[str, str] | None:
    """Return the variable and frequency recorded in a CMOR log filename."""
    match = LOG_NAME_RE.match(log_path.name)
    if match is None:
        return None
    return match.group("variable"), match.group("frequency")


def parse_log_variable(log_path: Path) -> str | None:
    """Extract the CMIP variable name from a CMOR log filename."""
    parsed = parse_log_name(log_path)
    return None if parsed is None else parsed[0]


def parse_log_file(log_path: Path) -> LogRecord | None:
    """Parse one CMOR log file for basic error markers."""
    variable = parse_log_variable(log_path)
    if variable is None:
        return None
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    error_lines = []
    for line in text.splitlines():
        if LOG_ERROR_RE.search(line):
            error_lines.append(line.strip())
    return LogRecord(
        variable=variable,
        path=str(log_path),
        has_error=bool(error_lines),
        has_success_marker=bool(LOG_SUCCESS_RE.search(text)),
        error_lines=error_lines[:10],
    )


def collect_log_records(
    log_dir: Path, expected_variables: set[str], frequency: str | None = None
) -> dict[str, list[LogRecord]]:
    """Collect log records for variables that belong to the selected subset."""
    records: dict[str, list[LogRecord]] = defaultdict(list)
    if not log_dir.is_dir():
        logger.warning("Log directory not found: %s", log_dir)
        return records
    # Recursive: cmor_driver.py writes its logfiles under the realm, and
    # older output has them all in one directory.
    for log_path in sorted(log_dir.rglob("*.log")):
        # Which variable a log is for is in its filename, so decide whether we
        # want it before reading it.  This directory holds every realm's logs,
        # and the log of a 3-D daily variable is not small.
        parsed = parse_log_name(log_path)
        if parsed is None:
            continue
        variable, log_frequency = parsed
        # Read only the logs for variables that this realm and frequency
        # expect.  One directory holds every realm's logs.
        if variable not in expected_variables:
            continue
        # The errors of one frequency say nothing about another.
        if frequency and log_frequency != frequency:
            continue
        record = parse_log_file(log_path)
        if record is None:
            continue

        records[record.variable].append(record)
    return records


def open_dataset_inventory(
    file_path: Path, variable: str
) -> tuple[str, list[str], dict[str, int]]:
    """Open a CMOR file and inspect the target data variable dimensions."""
    with xr.open_dataset(file_path, decode_times=False) as dataset:
        if variable in dataset.data_vars:
            data_var = variable
        else:
            candidates = [
                name
                for name in dataset.data_vars
                if not name.endswith("_bnds")
                and name not in {"time_bnds", "lat_bnds", "lon_bnds"}
            ]
            if not candidates:
                raise ValueError(f"No data variables found in {file_path}")
            data_var = candidates[0]
        array = dataset[data_var]
        dims = list(array.dims)
        sizes = {dim: int(array.sizes[dim]) for dim in array.dims}
    return data_var, dims, sizes


def scan_output_tree(
    cmip_root: Path,
    *,
    model: str,
    source_id: str,
    experiment: str,
    frequency: str,
    expected_variables: set[str],
    located_variables: set[str] | None = None,
    ensemble_member: str | None = None,
) -> tuple[dict[str, list[Path]], list[ProducedFileRecord], list[dict[str, str]]]:
    """Find and inspect CMOR files for the requested validation subset.

    The scan is restricted to the model's institution, exact source ID,
    experiment, frequency, and optional ensemble member. A file is retained
    only when its variable directory and dimension-folder form an exact
    branded name in ``expected_variables`` or ``located_variables``, as
    ``hur`` and ``tavg-p19-hxy-air`` form ``hur_tavg-p19-hxy-air``.

    Every retained path is added to the produced-file mapping. A file is
    opened and its dimensions recorded only when its branded name is in
    ``expected_variables``. Inspection failures are captured separately so one
    unreadable file does not stop the scan.

    Args:
        cmip_root: Root of the CMIP output tree, usually the ``CMIP7``
            directory.
        model: Model key used to determine the institution ID.
        source_id: Exact CMIP source ID directory to include.
        experiment: Experiment ID to include.
        frequency: Output frequency to include.
        expected_variables: Exact branded variable names to scan for and
            inspect.
        located_variables: Optional branded variable names to record the paths
            of without opening them, for variables another realm owns where
            the report needs only to know whether output exists.
        ensemble_member: Optional ensemble label filter, such as
            ``r1i1p1f1``.

    Returns:
        A tuple containing paths grouped by branded variable name, one
        inventory record per successfully inspected file, and inspection
        errors for files that could not be opened or inspected.
    """
    produced: dict[str, list[Path]] = defaultdict(list)
    inventory: list[ProducedFileRecord] = []
    inspection_errors: list[dict[str, str]] = []
    institution_id = MODEL_NAMING_MAPS[model][0]
    retained_variables = set(expected_variables) | set(located_variables or ())
    # The glob matches a path such as
    # CMIP/NCC/NorESM3-LM/esm-hist/r1i1p1f1/glb/mon/tas/tavg-h2m-hxy-u/g253.
    # The region is '*' rather than 'glb' because siarea, siextent, sivol and
    # sisnmass are written under 'nh' and 'sh'.
    head = f"*/{institution_id}/{source_id}/{experiment}/*/*/{frequency}/*/*/*"
    # A file sits in a data version directory below the grid label, such as
    # v20261102, or directly below the grid label.
    found = set(cmip_root.glob(f"{head}/*/*.nc")) | set(cmip_root.glob(f"{head}/*.nc"))
    for file_path in sorted(found):
        relative = file_path.relative_to(cmip_root)
        # sys.exit(4)
        parts = relative.parts
        if len(parts) < 11:
            logger.debug("Skipping unexpected output path layout: %s", file_path)
            continue

        # The first ten parts are the activity id down to the grid label,
        # whether or not a data version directory follows them.
        (
            _,
            consortium,
            path_model,
            path_experiment,
            path_ensemble,
            region,
            path_frequency,
            variable,
            dimension_folder,
            grid_type,
        ) = parts[:10]

        if institution_id and consortium != institution_id:
            logger.debug("Skipping due to institution_id filter: %s", institution_id)
            continue
        if path_model != source_id:
            logger.debug("Skipping source_id %s; expected %s", path_model, source_id)
            continue
        if ensemble_member and path_ensemble != ensemble_member:
            logger.debug("Skipping due to ensemble filter: %s", ensemble_member)
            continue
        # Keep only the variables that this realm and frequency expect.  All
        # realms write their output into one CMIP7 output directory, and a
        # file's path records its variable but not the realm that produced it,
        # so its full branded name is the only way to distinguish variables.
        branded_variable = f"{variable}_{dimension_folder}"
        if branded_variable not in retained_variables:
            logger.debug("Not expected here, skipping: %s", variable)
            continue
        produced[branded_variable].append(file_path)
        # A variable another realm owns is listed but not opened, because the
        # report records only whether its output exists.
        if branded_variable not in expected_variables:
            continue
        try:
            data_var, dims, sizes = open_dataset_inventory(file_path, variable)
        except Exception as exc:  # pylint: disable=broad-except
            inspection_errors.append(
                {
                    "variable": variable,
                    "path": str(file_path),
                    "error": repr(exc),
                }
            )
            continue

        inventory.append(
            ProducedFileRecord(
                variable=variable,
                consortium=consortium,
                model=path_model,
                experiment=path_experiment,
                ensemble_member=path_ensemble,
                region=region,
                frequency=path_frequency,
                dimension_folder=dimension_folder,
                grid_type=grid_type,
                file_path=str(file_path),
                data_var=data_var,
                dims=dims,
                sizes=sizes,
            )
        )
    return produced, inventory, inspection_errors


def summarize_dimension_inventory(
    inventory: list[ProducedFileRecord],
) -> list[dict[str, Any]]:
    """Collapse file-level inventory into one summary row per variable."""
    grouped: dict[str, dict[str, set[str] | list[dict[str, Any]]]] = {}
    for record in inventory:
        bucket = grouped.setdefault(
            record.variable,
            {
                "dims": set(),
                "dimension_folders": set(),
                "grid_types": set(),
                "data_vars": set(),
                "sample_sizes": [],
                "sample_path": record.file_path,
            },
        )
        bucket["dims"].add(", ".join(record.dims))
        bucket["dimension_folders"].add(record.dimension_folder)
        bucket["grid_types"].add(record.grid_type)
        bucket["data_vars"].add(record.data_var)
        if len(bucket["sample_sizes"]) < 3:
            bucket["sample_sizes"].append(record.sizes)

    summary = []
    for variable in sorted(grouped):
        item = grouped[variable]
        summary.append(
            {
                "variable": variable,
                "dims": sorted(item["dims"]),
                "dimension_folders": sorted(item["dimension_folders"]),
                "grid_types": sorted(item["grid_types"]),
                "data_vars": sorted(item["data_vars"]),
                "sample_sizes": item["sample_sizes"],
                "sample_path": item["sample_path"],
            }
        )
    return summary


def write_json_report(report: dict[str, Any], output_path: Path) -> None:
    """Write the main validation report as JSON."""
    output_path.write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )


def write_csv_rows(rows: list[dict[str, Any]], output_path: Path) -> None:
    """Write a homogeneous list of dict rows to CSV."""
    if not rows:
        output_path.write_text("", encoding="utf-8")
        return
    fieldnames = sorted({field for row in rows for field in row})
    with open(output_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown_summary(report: dict[str, Any], output_path: Path) -> None:
    """Write a concise markdown summary."""
    lines = [
        "# CMOR Validation Summary",
        "",
        f"- Model: {report['scope']['model']}",
        f"- Source ID: {report['scope']['source_id']}",
        f"- Realm: {report['scope']['realm']}",
        f"- Experiment: {report['scope']['experiment']}",
        f"- Frequency: {report['scope']['frequency']}",
        f"- Mapped variables: {report['counts']['mapped_variables']}",
        f"- Expected variables (excluding inferred-off AeroCom/COSP): "
        f"{report['counts']['expected_variables']}",
        f"- Produced variables: {report['counts']['produced_variables']}",
        f"- Variables with log errors: {report['counts']['variables_with_log_errors']}",
        f"- Mapping exists but variable not written: "
        f"{report['counts']['missing_variables']}",
        f"- Requiring an inferred-off diagnostic package: "
        f"{report['counts'].get('requires_diag_pack', 0)}",
        f"- Of those, variables whose source field the model did not write: "
        f"{report['counts'].get('missing_with_absent_source_fields', 0)}",
        f"- Mapped to another realm: {report['counts']['mapped_elsewhere']}",
        f"- Mapped elsewhere but not found in output: "
        f"{report['counts']['mapped_elsewhere_missing']}",
        f"- No mapping exists for variable: "
        f"{report['counts']['unmapped_requested_variables']}",
        f"- Redundant files: {report['counts']['redundant_files']}",
        "",
        "## Diagnostic Packages",
        "",
    ]
    diag_packs = report.get("diag_packs", {})
    if diag_packs:
        for package, state in sorted(diag_packs.items()):
            detected = ", ".join(state.get("detected_fields", [])) or "none"
            lines.append(
                f"- {package}: {state['status']} "
                f"(mode={state['mode']}, source={state['source']}, "
                f"detected fields: {detected})"
            )
    else:
        lines.append("- No NorESM diagnostic-package inference applies.")
    lines.extend(
        [
            "",
            "## Variables Requiring an Inferred-Off Diagnostic Package",
            "",
        ]
    )
    if report.get("requires_diag_pack"):
        for item in report["requires_diag_pack"]:
            lines.append(
                f"- {item['variable']} ({item['status']}): "
                f"packs={', '.join(item['packs'])}; "
                f"source fields={', '.join(item['source_fields'])}"
            )
    else:
        lines.append("- None")
    lines.extend(
        [
            "",
            "## Variables With Log Errors",
            "",
        ]
    )
    for variable in report["variables_with_log_errors"]:
        lines.append(f"- {variable}")
    lines.extend(["", "## Mapping Exists But Variable Not Written", ""])
    missing_reasons = {
        item["variable"]: item["reason"]
        for item in report.get("missing_variable_diagnosis", [])
    }
    for variable in report["expected_but_not_produced"]:
        reason = missing_reasons.get(variable)
        lines.append(f"- {variable}" + (f" — {reason}" if reason else ""))
    lines.extend(["", "## Variables Mapped to Another Realm", ""])
    for item in report["mapped_elsewhere"]:
        status = "found in shared output" if item["found_in_output"] else "not found"
        lines.append(
            f"- {item['variable']} (owner: {', '.join(item['owner_realms'])}; "
            f"{status})"
        )
    lines.extend(["", "## No Mapping Exists For Variable", ""])
    for variable in report["unmapped_requested_variables"]:
        lines.append(f"- {variable}")
    lines.extend(["", "## Variables Mapped to Another Realm", ""])
    for item in report["mapped_elsewhere"]:
        status = "found in shared output" if item["found_in_output"] else "not found"
        lines.append(
            f"- {item['variable']} (owner: {', '.join(item['owner_realms'])}; "
            f"{status})"
        )
    lines.extend(["", "## No Mapping Exists For Variable", ""])
    for variable in report["unmapped_requested_variables"]:
        lines.append(f"- {variable}")
    lines.extend(["", "## Redundant Files", ""])
    for item in report["redundant_files"]:
        lines.append(f"- {item['redundant']} (covered by {item['covered_by']})")
    lines.extend(["", "## Produced Variable Inventory", ""])
    for item in report["dimension_inventory"]:
        dims = "; ".join(item["dims"])
        grids = ", ".join(item["grid_types"])
        lines.append(f"- {item['variable']}: dims={dims}; grids={grids}")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


VERTICAL_DIM_PREFIXES = ("lev", "plev", "depth", "alt", "olevel", "sdepth", "height")


def _find_lat_dim(array: xr.DataArray) -> str | None:
    """Return the latitude dimension name, if the array has one."""
    return next((dim for dim in array.dims if dim.lower() in {"lat", "latitude"}), None)


def _find_vertical_dim(array: xr.DataArray) -> str | None:
    """Return the vertical dimension name (non-scalar), if the array has one."""
    for dim in array.dims:
        if dim.lower().startswith(VERTICAL_DIM_PREFIXES) and array.sizes[dim] > 1:
            return dim
    return None


def _reduce_mean(array: xr.DataArray, reduce_dims: list[str]) -> xr.DataArray:
    """Average over the given dims, weighting by cos(latitude) when present."""
    if not reduce_dims:
        return array
    lat_dim = next(
        (dim for dim in reduce_dims if dim.lower() in {"lat", "latitude"}), None
    )
    if lat_dim is not None:
        weights = np.cos(np.deg2rad(array[lat_dim]))
        return array.weighted(weights).mean(dim=reduce_dims, skipna=True)
    return array.mean(dim=reduce_dims, skipna=True)


def _title_units(array: xr.DataArray) -> str:
    """Units suffix for plot titles; dimensionless '1' is not worth printing."""
    units = array.attrs.get("units", "")
    return "" if units == "1" else f" {units}"


def _area_weighted_mean(array: xr.DataArray) -> float:
    """Mean over all dims, weighted by cos(latitude) when a lat dim exists."""
    return float(_reduce_mean(array, list(array.dims)))


def _plot_files(
    file_paths: list[Path], plot_years: tuple[int, int] | None
) -> list[Path]:
    """Return the files of a variable that a plot has to open."""
    if plot_years is None or not file_paths:
        return file_paths
    kept = files_in_years(file_paths, *plot_years)
    if not kept:
        raise ValueError(f"no file holds {_years_words(plot_years)}")
    return kept


def _plot_times(
    array: xr.DataArray, plot_years: tuple[int, int] | None
) -> xr.DataArray:
    """Return the times of a variable that a plot covers.

    The files are opened lazily, so selecting the years before averaging
    means that only those years are read from disk.
    """
    if plot_years is None:
        return array
    selected = select_years(array, *plot_years)
    if selected is None:
        raise ValueError(f"no time falls in {_years_words(plot_years)}")
    return selected


def _years_words(plot_years: tuple[int, int]) -> str:
    """Return a range of years in words, for a plot title or a message."""
    first, last = plot_years
    return f"year {first}" if first == last else f"years {first}-{last}"


def _time_mean_words(plot_years: tuple[int, int] | None) -> str:
    """Return the words in a plot title for the mean over the plotted times."""
    if plot_years is None:
        return "time-mean"
    return f"mean of {_years_words(plot_years)}"


def _open_variable_timeseries(
    file_paths: list[Path],
    variable: str,
    plot_years: tuple[int, int] | None = None,
) -> xr.DataArray | None:
    """Open a variable across files and reduce it to a 1D time series if possible.

    The spatial reduction is weighted by cos(latitude) when a latitude
    dimension is present, so the series is an area-weighted global mean.
    """
    file_paths = _plot_files(file_paths, plot_years)
    if not file_paths:
        return None
    with xr.open_mfdataset(
        file_paths,
        combine="by_coords",
        # All four combine options are stated rather than left to xarray's
        # defaults, which are changing.  These three functions reduce a
        # variable to a figure, so only the time-varying data needs
        # concatenating and the grid can be taken from the first file.
        # A variable is written as one file per window of years, so a
        # fifty-year run gives five files that are opened here as one series.
        # The grid cell areas have no time dimension and are identical in all
        # five, so "override" takes them from the first file rather than
        # reading all five and checking that they match.  "minimal" does the
        # same for the coordinates, and the two settings have to agree.
        data_vars="minimal",
        compat="override",
        coords="minimal",
        join="outer",
        decode_times=xr.coders.CFDatetimeCoder(use_cftime=True),
    ) as dataset:
        data_var = (
            variable if variable in dataset.data_vars else list(dataset.data_vars)[0]
        )
        array = dataset[data_var]
        if "time" not in array.dims:
            return None
        array = _plot_times(array, plot_years)
        reduce_dims = [
            dim for dim in array.dims if dim != "time" and not dim.endswith("bnds")
        ]
        attrs = array.attrs
        array = _reduce_mean(array, reduce_dims)
        array.attrs = attrs
        return array.load()


def _open_variable_map(
    file_paths: list[Path],
    variable: str,
    plot_years: tuple[int, int] | None = None,
) -> xr.DataArray | None:
    """Open a variable across files and reduce it to a 2D spatial field if possible."""
    file_paths = _plot_files(file_paths, plot_years)
    if not file_paths:
        return None
    with xr.open_mfdataset(
        file_paths,
        combine="by_coords",
        # All four combine options are stated rather than left to xarray's
        # defaults, which are changing.  These three functions reduce a
        # variable to a figure, so only the time-varying data needs
        # concatenating and the grid can be taken from the first file.
        # A variable is written as one file per window of years, so a
        # fifty-year run gives five files that are opened here as one series.
        # The grid cell areas have no time dimension and are identical in all
        # five, so "override" takes them from the first file rather than
        # reading all five and checking that they match.  "minimal" does the
        # same for the coordinates, and the two settings have to agree.
        data_vars="minimal",
        compat="override",
        coords="minimal",
        join="outer",
        decode_times=xr.coders.CFDatetimeCoder(use_cftime=True),
    ) as dataset:
        data_var = (
            variable if variable in dataset.data_vars else list(dataset.data_vars)[0]
        )
        array = _plot_times(dataset[data_var], plot_years)
        if "time" in array.dims:
            array = array.mean(dim="time", skipna=True)
        spatial_dims = [
            dim
            for dim in array.dims
            if dim.lower()
            in {"lat", "lon", "latitude", "longitude", "xh", "yh", "i", "j"}
        ]
        if len(spatial_dims) != 2:
            return None
        extra_dims = [dim for dim in array.dims if dim not in spatial_dims]
        if extra_dims:
            array = array.isel({dim: 0 for dim in extra_dims})
        return array.load()


def _open_variable_zonal(
    file_paths: list[Path],
    variable: str,
    plot_years: tuple[int, int] | None = None,
) -> xr.DataArray | None:
    """Open a variable and reduce it to a (level, latitude) zonal-mean section.

    Returns None unless the variable has both a latitude dimension and a
    non-scalar vertical dimension; all other dimensions are averaged away.
    """
    file_paths = _plot_files(file_paths, plot_years)
    if not file_paths:
        return None
    with xr.open_mfdataset(
        file_paths,
        combine="by_coords",
        # All four combine options are stated rather than left to xarray's
        # defaults, which are changing.  These three functions reduce a
        # variable to a figure, so only the time-varying data needs
        # concatenating and the grid can be taken from the first file.
        # A variable is written as one file per window of years, so a
        # fifty-year run gives five files that are opened here as one series.
        # The grid cell areas have no time dimension and are identical in all
        # five, so "override" takes them from the first file rather than
        # reading all five and checking that they match.  "minimal" does the
        # same for the coordinates, and the two settings have to agree.
        data_vars="minimal",
        compat="override",
        coords="minimal",
        join="outer",
        decode_times=xr.coders.CFDatetimeCoder(use_cftime=True),
    ) as dataset:
        data_var = (
            variable if variable in dataset.data_vars else list(dataset.data_vars)[0]
        )
        array = _plot_times(dataset[data_var], plot_years)
        vertical_dim = _find_vertical_dim(array)
        lat_dim = _find_lat_dim(array)
        if vertical_dim is None or lat_dim is None:
            return None
        reduce_dims = [
            dim
            for dim in array.dims
            if dim not in (vertical_dim, lat_dim) and not dim.endswith("bnds")
        ]
        attrs = array.attrs
        array = array.mean(dim=reduce_dims, skipna=True)
        array.attrs = attrs
        return array.transpose(vertical_dim, lat_dim).load()


def _pyplot():
    """Return matplotlib's pyplot drawing to files, or None when it is absent."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    return plt


def _draw_timeseries(
    variable: str,
    file_paths: list[Path],
    plot_dir: Path,
    plot_years: tuple[int, int] | None,
) -> Path | None:
    """Draw one variable's composite-mean time series, if it has one."""
    plt = _pyplot()
    series = _open_variable_timeseries(file_paths, variable.split("_")[0], plot_years)
    if series is None:
        return None
    fig, axis = plt.subplots(figsize=(8, 4.5))
    axis.plot(get_plottble_times(series), series.values, linewidth=1.0)
    mean_value = float(series.mean(skipna=True))
    mean_name = "global mean"
    if plot_years is not None:
        mean_name += f" of {_years_words(plot_years)}"
    axis.set_title(f"{variable}\n{mean_name}: {mean_value:.4g}{_title_units(series)}")
    axis.set_xlabel("Time (years)")
    axis.set_ylabel(
        f"{variable.split('_')[0]} ({series.attrs.get('units', 'unknown')})"
    )
    fig.tight_layout()
    output_path = plot_dir / f"timeseries_{variable}.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def get_plottble_times(tseries: xr.DataArray) -> np.ndarray:
    monlength = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype=int)
    strings = [date.strftime("%Y-%m-%d") for date in tseries["time"].values]
    numbers_lists = [strings.split("-") for strings in strings]
    numbers = np.array(
        [
            (365 * int(val[0]) + monlength[: int(val[1])].sum() + int(val[2])) / 365.0
            for val in numbers_lists
        ],
        dtype=float,
    )
    return numbers


def _map_plot_kwargs(field: xr.DataArray) -> dict[str, Any]:
    """Choose robust color limits and a colormap for a time-mean map.

    Color limits span the 2nd-98th percentile so a few extreme cells do not
    wash out the rest of the map. A diverging colormap centered on zero is
    used only when both signs carry substantial amplitude, so small negative
    values from regridding noise do not trigger it on non-negative fields.
    """
    values = field.values
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {}
    low, high = np.percentile(finite, [2.0, 98.0])
    if low == high:
        return {}
    if low < 0.0 < high and min(-low, high) > 0.05 * max(-low, high):
        limit = max(-low, high)
        return {"vmin": -limit, "vmax": limit, "cmap": "RdBu_r"}
    return {"vmin": float(low), "vmax": float(high), "cmap": "viridis"}


def _draw_map(
    variable: str,
    file_paths: list[Path],
    plot_dir: Path,
    plot_years: tuple[int, int] | None,
) -> Path | None:
    """Draw one variable's time-mean map, where the data shape allows it."""
    plt = _pyplot()
    field = _open_variable_map(file_paths, variable.split("_")[0], plot_years)
    if field is None:
        return None
    fig, axis = plt.subplots(figsize=(8, 4.5))
    field.plot(ax=axis, **_map_plot_kwargs(field))
    mean_value = _area_weighted_mean(field)
    axis.set_title(
        f"{variable} {_time_mean_words(plot_years)} — "
        f"global mean {mean_value:.4g}{_title_units(field)}"
    )
    output_path = plot_dir / f"map_{variable}.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _draw_zonal(
    variable: str,
    file_paths: list[Path],
    plot_dir: Path,
    plot_years: tuple[int, int] | None,
) -> Path | None:
    """Draw one variable's time-mean zonal-mean section, if it has levels."""
    plt = _pyplot()
    field = _open_variable_zonal(file_paths, variable.split("_")[0], plot_years)
    if field is None:
        return None
    fig, axis = plt.subplots(figsize=(8, 4.5))
    field.plot(ax=axis, **_map_plot_kwargs(field))
    vertical_dim = field.dims[0]
    if field[vertical_dim].attrs.get("positive") == "down":
        axis.invert_yaxis()
    axis.set_title(f"{variable} zonal {_time_mean_words(plot_years)}")
    output_path = plot_dir / f"zonal_{variable}.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


# The kinds of plot, under the names the validation report files them by, with
# the words a message uses for each.
PLOT_KINDS = {
    "timeseries": (_draw_timeseries, "time series"),
    "maps": (_draw_map, "map"),
    "zonal": (_draw_zonal, "zonal mean"),
}


def plot_variable(
    variable: str,
    file_paths: list[Path],
    plot_dir: Path,
    kinds: Sequence[str],
    plot_years: tuple[int, int] | None = None,
) -> tuple[dict[str, str], list[str]]:
    """Draw the plots of one variable.

    Returns the path of each plot drawn, by kind, and a message for each kind
    that failed. The messages are returned and not logged, because this runs
    in a worker process whose log lines would not reach the step log.
    """
    drawn = {}
    problems = []
    for kind in kinds:
        draw, words = PLOT_KINDS[kind]
        try:
            output_path = draw(variable, file_paths, plot_dir, plot_years)
        except Exception as exc:  # pylint: disable=broad-except
            problems.append(f"Could not plot {words} for {variable}: {exc!r}")
            continue
        if output_path is not None:
            drawn[kind] = str(output_path)
    return drawn, problems


def _start_plot_worker() -> None:
    """Prepare one plot worker process.

    Each worker reads its files one piece at a time. Dask would otherwise
    start a thread per core in every worker, and several workers would then
    compete for the same cores.
    """
    die_with_parent()
    import dask

    dask.config.set(scheduler="synchronous")


def create_plots(
    produced_files: dict[str, list[Path]],
    plot_dir: Path,
    max_plots: int,
    kinds: Sequence[str],
    plot_years: tuple[int, int] | None = None,
    workers: int = 1,
) -> dict[str, dict[str, str]]:
    """Draw the plots of each produced variable, several variables at a time.

    Returns the plot paths by kind and then by variable. A plot that fails is
    logged and left out, because plots must not fail validation.
    """
    plots: dict[str, dict[str, str]] = {kind: {} for kind in PLOT_KINDS}
    variables = sorted(produced_files)[:max_plots]
    if not variables or not kinds:
        return plots
    if _pyplot() is None:
        logger.warning("matplotlib is not available; skipping the plots")
        return plots

    start = time.monotonic()
    results: dict[str, dict[str, str]] = {}

    def record(variable: str, drawn: dict[str, str], problems: list[str]) -> None:
        for problem in problems:
            logger.warning("%s", problem)
        results[variable] = drawn
        logger.info("Plotted %s (%d of %d)", variable, len(results), len(variables))

    workers = min(workers, len(variables))
    if workers <= 1:
        for variable in variables:
            record(
                variable,
                *plot_variable(
                    variable, produced_files[variable], plot_dir, kinds, plot_years
                ),
            )
    else:
        logger.info(
            "Plotting %d variables across %d worker processes",
            len(variables),
            workers,
        )
        # Freshly started processes, as in cmor_driver.py: a forked copy would
        # inherit the HDF5 and ESMF state of this process.
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_start_plot_worker,
        ) as pool:
            futures = {
                pool.submit(
                    plot_variable,
                    variable,
                    produced_files[variable],
                    plot_dir,
                    kinds,
                    plot_years,
                ): variable
                for variable in variables
            }
            for future in as_completed(futures):
                variable = futures[future]
                try:
                    drawn, problems = future.result()
                except Exception as exc:  # pylint: disable=broad-except
                    drawn, problems = {}, [f"Could not plot {variable}: {exc!r}"]
                record(variable, drawn, problems)
        logger.info(
            "The largest plot worker peaked at %.1f GB", _peak_worker_memory_gb()
        )

    # In variable order, whichever order the workers finished in.
    for variable in variables:
        for kind, path in results[variable].items():
            plots[kind][variable] = path
    logger.info(
        "Drew %d plots of %d variables in %.0f s",
        sum(len(paths) for paths in plots.values()),
        len(variables),
        time.monotonic() - start,
    )
    return plots


def build_report(
    args: argparse.Namespace,
    yaml_path: Path,
    expected_variables: list[str],
    log_records: dict[str, list[LogRecord]],
    produced_files: dict[str, list[Path]],
    dimension_inventory: list[dict[str, Any]],
    inspection_errors: list[dict[str, str]],
    plot_outputs: dict[str, dict[str, str]],
    variable_provenance: dict[str, dict[str, Any]],
    mapped_elsewhere: list[dict[str, Any]],
    unmapped_requested_variables: list[str],
    missing_variable_diagnosis: list[dict[str, Any]],
    plot_years: tuple[int, int] | None = None,
    requires_diag_pack: list[dict[str, Any]] | None = None,
    diag_packs: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build the structured validation report payload."""
    variables_with_log_errors = sorted(
        variable
        for variable, records in log_records.items()
        if any(record.has_error for record in records)
    )
    variables_with_log_errors_set = set(variables_with_log_errors)
    produced_variables = sorted(produced_files)
    requires_diag_pack = [
        item
        for item in (requires_diag_pack or [])
        if item["variable"] not in variables_with_log_errors_set
    ]
    requires_variables = {item["variable"] for item in requires_diag_pack}
    mapped_variable_set = set(expected_variables)
    expected_but_not_produced = sorted(
        (mapped_variable_set - set(produced_variables)) - requires_variables
    )
    missing_variable_diagnosis = [
        item
        for item in missing_variable_diagnosis
        if item["variable"] not in requires_variables
    ]
    flattened_log_records = [
        asdict(record) for records in log_records.values() for record in records
    ]
    # A variable's files should each cover a different period.  One whose
    # period lies inside another's repeats times the other already holds, so
    # one of the two is unwanted.
    redundant_files = [
        {
            "variable": variable,
            "redundant": str(redundant),
            "covered_by": covering.name,
        }
        for variable, paths in sorted(produced_files.items())
        for redundant, covering in redundant_pairs(paths)
    ]

    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "scope": {
            "model": args.model,
            "realm": args.realm,
            "experiment": args.experiment,
            "frequency": args.frequency,
            "ensemble_member": args.ensemble_member,
            "institution_id": MODEL_NAMING_MAPS.get(args.model, (None, ()))[0],
            "source_id": args.source_id,
            "root_output_path": str(Path(args.root_output_path).expanduser().resolve()),
            "yaml_path": str(yaml_path),
            "enforced_diag_packs": sorted(getattr(args, "enforce_diag_pack", [])),
        },
        "counts": {
            "mapped_variables": len(mapped_variable_set),
            "expected_variables": len(mapped_variable_set - requires_variables),
            "produced_variables": len(produced_variables),
            "variables_with_log_errors": len(variables_with_log_errors),
            "missing_variables": len(expected_but_not_produced),
            "requires_diag_pack": len(requires_diag_pack),
            "requires_aerocom": sum(
                item["status"] == "requires_aerocom" for item in requires_diag_pack
            ),
            "requires_cosp": sum(
                item["status"] == "requires_cosp" for item in requires_diag_pack
            ),
            "missing_with_absent_source_fields": sum(
                bool(item["fields_absent"]) for item in missing_variable_diagnosis
            ),
            "inspection_errors": len(inspection_errors),
            "mapped_elsewhere": len(mapped_elsewhere),
            "mapped_elsewhere_missing": sum(
                not item["found_in_output"] for item in mapped_elsewhere
            ),
            "unmapped_requested_variables": len(unmapped_requested_variables),
            "redundant_files": len(redundant_files),
        },
        "expected_variables": expected_variables,
        "variables_with_log_errors": variables_with_log_errors,
        "expected_but_not_produced": expected_but_not_produced,
        "missing_variable_diagnosis": missing_variable_diagnosis,
        "mapped_elsewhere": mapped_elsewhere,
        "unmapped_requested_variables": unmapped_requested_variables,
        "produced_variables": produced_variables,
        "dimension_inventory": dimension_inventory,
        "variable_provenance": variable_provenance,
        "log_records": flattened_log_records,
        "inspection_errors": inspection_errors,
        "redundant_files": redundant_files,
        "plots": plot_outputs,
        "diag_packs": diag_packs or {},
        "requires_diag_pack": requires_diag_pack,
        # The years the plots cover, or None when they cover every year.
        "plot_years": list(plot_years) if plot_years else None,
    }


def print_summary(report: dict[str, Any]) -> None:
    """Print a concise terminal summary."""
    print(
        f"Validated {report['counts']['mapped_variables']} mapped variables; "
        f"{report['counts']['expected_variables']} expected after inferred-off "
        f"AeroCom/COSP exclusions; "
        f"found {report['counts']['produced_variables']} produced, "
        f"{report['counts']['variables_with_log_errors']} with log errors, "
        f"{report['counts']['missing_variables']} missing."
    )
    if report["counts"].get("requires_diag_pack"):
        print(
            "Variables requiring an inferred-off diagnostic package: "
            f"{report['counts']['requires_diag_pack']}."
        )
    for package, state in report.get("diag_packs", {}).items():
        detected = ", ".join(state.get("detected_fields", [])) or "none"
        print(
            f"{package}: {state['status']} "
            f"(mode={state['mode']}, source={state['source']}, "
            f"detected_fields={detected})"
        )
    print(
        f"Mapped to another realm: {report['counts']['mapped_elsewhere']}; "
        f"not found in shared output: "
        f"{report['counts']['mapped_elsewhere_missing']}; "
        f"unmapped: {report['counts']['unmapped_requested_variables']}."
    )
    if report["variables_with_log_errors"]:
        print("Variables with log errors:")
        for variable in report["variables_with_log_errors"]:
            print(f"  - {variable}")
    if report.get("requires_diag_pack"):
        print("Variables requiring an inferred-off diagnostic package:")
        for item in report["requires_diag_pack"]:
            print(
                f"  - {item['variable']} ({item['status']}): "
                f"source fields={', '.join(item['source_fields'])}"
            )
    if report["expected_but_not_produced"]:
        reasons = {
            item["variable"]: item["reason"]
            for item in report.get("missing_variable_diagnosis", [])
        }
        print("Mapping exists but variable not written:")
        for variable in report["expected_but_not_produced"]:
            print(f"  - {variable}")
            if variable in reasons:
                print(f"    {reasons[variable]}")
    if report["redundant_files"]:
        print(
            "Files whose period another file of the same variable also covers, "
            "so those times appear twice. A run killed while writing a variable "
            "leaves one, and so does rerunning a variable with a different "
            "window of years. Decide which file is wanted and delete the other:"
        )
        for item in report["redundant_files"]:
            print(f"  - {item['redundant']}")
            print(f"    covered by {item['covered_by']}")


def main() -> int:
    """Run the CMOR output validation workflow."""
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    cmip_root = resolve_cmip_root(args.root_output_path)
    logs_dir = resolve_logs_dir(args.root_output_path, cmip_root)
    report_dir = (
        Path(args.report_dir).expanduser().resolve()
        if args.report_dir
        else default_report_dir(args)
    )
    report_dir.mkdir(parents=True, exist_ok=True)

    yaml_path = get_yaml_path(args.model, args.realm, args.custom_yaml)
    yaml_variables = load_yaml_variables(yaml_path)
    selected_mapping = Mapping.from_yaml(yaml_path)
    selected_mapping.default_freq = args.frequency
    mappings = load_mapping_catalog(
        args.model,
        REALM_YAML_MAP,
        selected_realm=args.realm,
        selected_mapping=selected_mapping,
    )
    owners = mapping_owners(mappings, args.frequency)
    requested_variables = get_requested_variables(
        args.realm, args.experiment, args.frequency
    )
    candidate_names = (
        set(requested_variables)
        if requested_variables is not None
        else set(yaml_variables)
    )
    if args.variables:
        candidate_names &= set(args.variables)
    ownership, expected_variables = classify_validation_variables(
        candidate_names, owners, args.realm, yaml_variables
    )
    mapped_elsewhere_names = set(ownership.mapped_elsewhere)
    unmapped_requested_variables = sorted(ownership.unmapped)
    expected_variable_set = set(expected_variables)
    if not expected_variable_set:
        logger.warning(
            "The data request asks for no %s variables at %s frequency, so "
            "there is nothing to validate here.",
            args.realm,
            args.frequency,
        )

    log_records = collect_log_records(logs_dir, expected_variable_set, args.frequency)
    scanned_files, inventory_records, inspection_errors = scan_output_tree(
        cmip_root,
        model=args.model,
        source_id=args.source_id,
        experiment=args.experiment,
        frequency=args.frequency,
        expected_variables=expected_variable_set,
        located_variables=mapped_elsewhere_names,
        ensemble_member=args.ensemble_member,
    )
    produced_files = select_produced_files(expected_variables, scanned_files)
    dimension_inventory = summarize_dimension_inventory(inventory_records)
    mapped_elsewhere = []
    for variable, owner_realms in sorted(ownership.mapped_elsewhere.items()):
        matches = [str(path) for path in scanned_files.get(variable, [])]
        mapped_elsewhere.append(
            {
                "variable": variable,
                "owner_realms": list(owner_realms),
                "found_in_output": bool(matches),
                "files": matches,
            }
        )

    plot_outputs = {"timeseries": {}, "maps": {}, "zonal": {}}
    if args.plot_timeseries or args.plot_maps:
        plot_dir = (
            Path(args.plot_dir).expanduser().resolve()
            if args.plot_dir
            else report_dir / "plots"
        )
        plot_dir.mkdir(parents=True, exist_ok=True)
        kinds = []
        if args.plot_timeseries:
            kinds.append("timeseries")
        if args.plot_maps:
            kinds += ["maps", "zonal"]
        plot_outputs = create_plots(
            produced_files,
            plot_dir,
            args.max_plots,
            kinds,
            args.plot_years,
            args.plot_workers,
        )
        # Store paths relative to the report directory so the HTML interface
        # keeps working when validation_reports/ is copied or synced elsewhere.
        for plot_kind, paths in plot_outputs.items():
            plot_outputs[plot_kind] = {
                variable: relative_to_report(path, report_dir)
                for variable, path in paths.items()
            }

    variable_provenance = build_variable_provenance(yaml_variables, expected_variables)

    missing_variables = sorted(expected_variable_set - set(produced_files))
    timeseries_dir = resolve_timeseries_dir(
        args.root_output_path, args.realm, args.timeseries_dir
    )
    pack_fields = load_diag_pack_fields(args.model)
    diag_packs = resolve_diag_pack_states(
        args.model,
        timeseries_dir,
        pack_fields,
        getattr(args, "enforce_diag_pack", []),
    )
    active_packs = {
        package for package, state in diag_packs.items() if state["status"] == "on"
    }
    variables_with_log_errors = {
        variable
        for variable, records in log_records.items()
        if any(record.has_error for record in records)
    }
    missing_variables_for_classification = [
        variable
        for variable in missing_variables
        if variable not in variables_with_log_errors
    ]
    requires_diag_pack = classify_diag_pack_variables(
        missing_variables_for_classification,
        selected_mapping,
        args.frequency,
        pack_fields,
        active_packs,
    )
    requires_variables = {item["variable"] for item in requires_diag_pack}
    ordinary_missing_variables = [
        variable for variable in missing_variables if variable not in requires_variables
    ]

    missing_variable_diagnosis = []
    if ordinary_missing_variables and timeseries_dir is None:
        logger.warning(
            "No time series directory was found for realm %s, so the %d "
            "variables that were not written are reported without a reason. "
            "Pass --timeseries-dir to validate_cmor_output.py to name it.",
            args.realm,
            len(ordinary_missing_variables),
        )
    elif ordinary_missing_variables:
        missing_variable_diagnosis = diagnose_missing_variables(
            ordinary_missing_variables,
            selected_mapping,
            timeseries_dir,
            args.model,
            args.realm,
            args.frequency,
        )

    report = build_report(
        args,
        yaml_path,
        expected_variables,
        log_records,
        produced_files,
        dimension_inventory,
        inspection_errors,
        plot_outputs,
        variable_provenance,
        mapped_elsewhere,
        unmapped_requested_variables,
        missing_variable_diagnosis,
        plot_years=args.plot_years,
        requires_diag_pack=requires_diag_pack,
        diag_packs=diag_packs,
    )

    write_json_report(report, report_dir / "validation_summary.json")
    write_csv_rows(report["log_records"], report_dir / "log_records.csv")
    write_csv_rows(
        [
            {
                "variable": item["variable"],
                "reason": item["reason"],
                "source_model_vars": "; ".join(item["source_model_vars"]),
                "fields_absent": "; ".join(item["fields_absent"]),
                "fields_in_other_history_files": "; ".join(
                    item["fields_in_other_history_files"]
                ),
                "include_patterns": "; ".join(item["include_patterns"]),
            }
            for item in report["missing_variable_diagnosis"]
        ]
        or [{"variable": variable} for variable in report["expected_but_not_produced"]],
        report_dir / "missing_variables.csv",
    )
    write_csv_rows(
        [
            {
                "variable": item["variable"],
                "status": item["status"],
                "packs": "; ".join(item["packs"]),
                "disabled_packs": "; ".join(item["disabled_packs"]),
                "source_fields": "; ".join(item["source_fields"]),
            }
            for item in report["requires_diag_pack"]
        ],
        report_dir / "requires_diag_pack.csv",
    )
    write_csv_rows(report["mapped_elsewhere"], report_dir / "mapped_elsewhere.csv")
    write_csv_rows(
        [{"variable": variable} for variable in report["unmapped_requested_variables"]],
        report_dir / "unmapped_variables.csv",
    )
    write_csv_rows(
        report["dimension_inventory"], report_dir / "dimension_inventory.csv"
    )
    write_csv_rows(report["inspection_errors"], report_dir / "inspection_errors.csv")
    write_csv_rows(report["redundant_files"], report_dir / "redundant_files.csv")
    write_markdown_summary(report, report_dir / "validation_summary.md")

    print_summary(report)
    print(f"Validation report written to {report_dir / 'validation_summary.json'}")
    if plot_outputs["timeseries"]:
        print(f"Time-series plots written to {plot_dir}")
    if plot_outputs["maps"]:
        print(f"Map plots written to {plot_dir}")

    if args.html or args.html_dir:
        from cmip7_prep.build_validation_html import build_site

        index_path = build_site(report_dir.parent, args.html_dir)
        print(f"HTML interface written to {index_path}")

    # An unmapped variable means no YAML maps it yet, which is a gap in the
    # mappings rather than a fault in this run's output.  The report lists them;
    # failing on them would make --strict fail for every realm that has one.
    if args.strict and (
        report["variables_with_log_errors"]
        or report["expected_but_not_produced"]
        or report["counts"]["mapped_elsewhere_missing"]
        or report["redundant_files"]
    ):
        return RAN_AND_FOUND_PROBLEMS
    return RAN_AND_PASSED


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except BaseException:  # pylint: disable=broad-except
        logger.exception("Validation could not run")
        sys.exit(COULD_NOT_RUN)
