#!/usr/bin/env python3

"""Build a static HTML interface for browsing CMOR validation results.

This script scans ``<reports-dir>/*/validation_summary.json`` files written by
``validate_cmor_output.py`` and generates a self-contained static site at
``<reports-dir>/index.html``. Every validation run for another experiment,
realm or frequency adds a new subset directory; re-running this builder picks
it up, so the interface grows incrementally.

The site also shows the ``run_report*.json`` files that run_reference_case.py
writes into the same directory: each step of a run with its result, time and
workers, and the command the run was started with.

The site needs no web server: all report data is embedded in ``site_data.js``
and plot images are referenced with relative paths, so opening ``index.html``
directly (``file://``) works, and the whole ``validation_reports/`` folder can
be copied or synced as one unit.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger("cmip7_prep.build_validation_html")

DATA_FILENAME = "site_data.js"
INDEX_FILENAME = "index.html"
# run_reference_case.py writes one run report for each period it is run over.
RUN_REPORT_GLOB = "run_report*.json"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Build a static HTML interface from CMOR validation reports"
    )
    parser.add_argument(
        "--root-output-path",
        default=None,
        help="Root output directory containing validation_reports/",
    )
    parser.add_argument(
        "--reports-dir",
        default=None,
        help="Directory containing per-subset validation report folders "
        "(overrides <root-output-path>/validation_reports)",
    )
    parser.add_argument(
        "--html-dir",
        default=None,
        help="Directory to write the site to; defaults to the reports "
        "directory. When it differs, plot images are copied in so the "
        "site is self-contained (e.g. for a www-served directory).",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level",
    )
    return parser.parse_args()


def resolve_reports_dir(root_output_path: str | None, reports_dir: str | None) -> Path:
    """Resolve the validation reports directory from the CLI arguments."""
    if reports_dir:
        path = Path(reports_dir).expanduser().resolve()
    elif root_output_path:
        path = Path(root_output_path).expanduser().resolve() / "validation_reports"
    else:
        raise ValueError("Either --root-output-path or --reports-dir is required")
    if not path.is_dir():
        raise FileNotFoundError(f"Reports directory not found: {path}")
    return path


def collect_reports(reports_dir: Path) -> list[dict[str, Any]]:
    """Load reports, preferring source-specific reports over legacy reports."""
    subsets = []
    for summary_path in sorted(reports_dir.glob("*/validation_summary.json")):
        try:
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Skipping unreadable report %s: %r", summary_path, exc)
            continue
        payload["subset_id"] = summary_path.parent.name
        subsets.append(payload)

    def scope_key(report: dict[str, Any]) -> tuple[Any, ...] | None:
        scope = report.get("scope") or {}
        identity = ("model", "realm", "experiment", "frequency")
        if not all(scope.get(key) is not None for key in identity):
            return None
        return (*[scope[key] for key in identity], scope.get("ensemble_member"))

    source_specific_scopes = {
        key
        for report in subsets
        if (report.get("scope") or {}).get("source_id")
        and (key := scope_key(report)) is not None
    }
    return [
        report
        for report in subsets
        if (report.get("scope") or {}).get("source_id")
        or scope_key(report) not in source_specific_scopes
    ]


def _first_year(run: dict[str, Any]) -> int:
    """Return the first year of a run report's period, or -1 without one."""
    first = str(run.get("period") or "").split("-", 1)[0]
    return int(first) if first.isdigit() else -1


def collect_run_reports(reports_dir: Path) -> list[dict[str, Any]]:
    """Load the run reports in a directory, earliest period first."""
    runs = []
    for path in sorted(reports_dir.glob(RUN_REPORT_GLOB)):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Skipping unreadable run report %s: %r", path, exc)
            continue
        if isinstance(payload, dict) and payload.get("steps"):
            runs.append(payload)
    return sorted(runs, key=_first_year)


def _plot_href(subset_prefix: str, plot_path: str | None) -> str | None:
    """Turn a report-relative plot path into an href relative to the site."""
    if not plot_path:
        return None
    if Path(plot_path).is_absolute():
        # Older reports stored absolute paths; these only render on the
        # machine that produced them but are kept rather than dropped.
        return plot_path
    return f"{subset_prefix}/{plot_path}"


def build_variable_rows(
    report: dict[str, Any], subset_prefix: str
) -> list[dict[str, Any]]:
    """Flatten one subset report into per-variable rows for the browse view."""
    expected = set(report.get("expected_variables", []))
    produced = set(report.get("produced_variables", []))
    missing = set(report.get("expected_but_not_produced", []))
    with_errors = set(report.get("variables_with_log_errors", []))
    provenance = report.get("variable_provenance", {})
    diagnosis = {
        item["variable"]: item for item in report.get("missing_variable_diagnosis", [])
    }
    requires = {item["variable"]: item for item in report.get("requires_diag_pack", [])}

    error_lines: dict[str, list[str]] = {}
    for record in report.get("log_records", []):
        if record.get("error_lines"):
            error_lines.setdefault(record["variable"], []).extend(record["error_lines"])

    inventory_by_short_name = {
        item["variable"]: item for item in report.get("dimension_inventory", [])
    }

    plots = report.get("plots", {})
    timeseries_plots = plots.get("timeseries", {})
    map_plots = plots.get("maps", {})
    zonal_plots = plots.get("zonal", {})
    # Reports from before per-variable plots stored lists; ignore those.
    if not isinstance(timeseries_plots, dict):
        timeseries_plots = {}
    if not isinstance(map_plots, dict):
        map_plots = {}
    if not isinstance(zonal_plots, dict):
        zonal_plots = {}

    rows = []
    for variable in sorted(expected | produced):
        short_name = variable.split("_")[0]
        inventory = inventory_by_short_name.get(short_name, {})
        zero_dims = sorted(
            {
                dim
                for sizes in inventory.get("sample_sizes", [])
                for dim, size in sizes.items()
                if size == 0
            }
        )
        # Tested before 'missing', because a variable CMOR failed on was never
        # written and so is in both sets.  The log error is the useful half.
        if variable in with_errors:
            status = "error"
        elif variable in requires:
            status = requires[variable]["status"]
        elif variable in missing:
            status = "missing"
        elif zero_dims:
            status = "empty"
        else:
            status = "ok"
        rows.append(
            {
                "name": variable,
                "short_name": short_name,
                "status": status,
                "produced": variable in produced,
                "error_lines": error_lines.get(variable, [])[:10],
                "zero_dims": zero_dims,
                "dims": inventory.get("dims", []),
                "grid_types": inventory.get("grid_types", []),
                "sample_path": inventory.get("sample_path"),
                "provenance": provenance.get(variable),
                "missing_reason": (diagnosis.get(variable) or {}).get("reason"),
                "fields_absent": (diagnosis.get(variable) or {}).get(
                    "fields_absent", []
                ),
                "diagnostic_packs": (requires.get(variable) or {}).get("packs", []),
                "diagnostic_source_fields": (requires.get(variable) or {}).get(
                    "source_fields", []
                ),
                "include_patterns": (diagnosis.get(variable) or {}).get(
                    "include_patterns", []
                ),
                "timeseries_plot": _plot_href(
                    subset_prefix, timeseries_plots.get(variable)
                ),
                "map_plot": _plot_href(subset_prefix, map_plots.get(variable)),
                "zonal_plot": _plot_href(subset_prefix, zonal_plots.get(variable)),
            }
        )
    for item in report.get("mapped_elsewhere", []):
        variable = item["variable"]
        rows.append(
            {
                "name": variable,
                "short_name": variable.split("_")[0],
                "status": "mapped_elsewhere",
                "produced": bool(item.get("found_in_output")),
                "error_lines": [],
                "zero_dims": [],
                "dims": [],
                "grid_types": [],
                "sample_path": None,
                "provenance": None,
                "mapping_owner": item.get("owner_realms", []),
                "found_in_output": bool(item.get("found_in_output")),
                "output_files": item.get("files", []),
                "timeseries_plot": None,
                "map_plot": None,
                "zonal_plot": None,
            }
        )
    return rows


def _missing_cause(item: dict[str, Any] | None) -> str:
    """Return why one variable was not written, from validation's diagnosis.

    The order is that of the reason validate_cmor_output.py words, so the count
    and the reason shown for a variable agree.
    """
    if not item:
        return "not_written"
    if not item.get("include_patterns"):
        return "no_stream"
    if item.get("fields_absent"):
        return "field_absent"
    if item.get("fields_in_other_history_files"):
        return "other_stream"
    if not item.get("source_model_vars"):
        return "no_source_field"
    return "step_log"


def problem_counts(report: dict[str, Any]) -> dict[str, int]:
    """Count one subset's problems by cause.

    A variable is counted once. One with a CMOR log error is counted as that
    and not as a variable that was not written.
    """
    with_errors = set(report.get("variables_with_log_errors", []))
    diagnosis = {
        item["variable"]: item for item in report.get("missing_variable_diagnosis", [])
    }
    counts: dict[str, int] = {"cmor_error": len(with_errors)}
    for variable in set(report.get("expected_but_not_produced", [])) - with_errors:
        cause = _missing_cause(diagnosis.get(variable))
        counts[cause] = counts.get(cause, 0) + 1
    counts["absent_from_other_realm"] = sum(
        not item.get("found_in_output") for item in report.get("mapped_elsewhere", [])
    )
    counts["redundant_files"] = len(report.get("redundant_files", []))
    counts["unreadable_files"] = len(report.get("inspection_errors", []))
    return {cause: count for cause, count in counts.items() if count}


def build_site_data(
    subsets: list[dict[str, Any]], runs: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    """Assemble the data payload embedded into the static site."""
    site_subsets = []
    for report in subsets:
        subset_prefix = report["subset_id"]
        site_subsets.append(
            {
                "subset_id": report["subset_id"],
                "generated_at": report.get("generated_at"),
                "scope": report.get("scope", {}),
                "counts": report.get("counts", {}),
                "plot_years": report.get("plot_years"),
                "problem_counts": problem_counts(report),
                "inspection_errors": report.get("inspection_errors", []),
                "mapped_elsewhere": report.get("mapped_elsewhere", []),
                "diag_packs": report.get("diag_packs", {}),
                "requires_diag_pack": report.get("requires_diag_pack", []),
                "unmapped_requested_variables": report.get(
                    "unmapped_requested_variables", []
                ),
                "variables": build_variable_rows(report, subset_prefix),
            }
        )
    return {
        "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "subsets": site_subsets,
        "runs": runs or [],
    }


def write_site_data(data: dict[str, Any], output_path: Path) -> None:
    """Write the embedded data payload as a script file (works over file://)."""
    payload = json.dumps(data, sort_keys=True).replace("</", "<\\/")
    output_path.write_text(
        f"window.CMOR_VALIDATION_DATA = {payload};\n", encoding="utf-8"
    )


INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CMOR Validation</title>
<style>
:root {
  --bg: #f6f7f9;
  --panel: #ffffff;
  --text: #1c2733;
  --muted: #5b6b7b;
  --border: #d7dde4;
  --accent: #1f6feb;
  --ok: #1a7f37;
  --ok-bg: #dafbe1;
  --error: #cf222e;
  --error-bg: #ffebe9;
  --missing: #9a6700;
  --missing-bg: #fff8c5;
  color-scheme: light dark;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #0d1117;
    --panel: #161b22;
    --text: #e6edf3;
    --muted: #8d96a0;
    --border: #30363d;
    --accent: #58a6ff;
    --ok: #3fb950;
    --ok-bg: #12261e;
    --error: #f85149;
    --error-bg: #2d1214;
    --missing: #d29922;
    --missing-bg: #272115;
  }
}
* { box-sizing: border-box; }
body {
  margin: 0;
  padding-block: 0 2rem;
  padding-inline: 16px;
  background: var(--bg);
  color: var(--text);
  font: 14px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
}
header {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 0.5rem 1rem;
  padding-block: 1rem 0.5rem;
}
header h1 { font-size: 1.3rem; margin: 0; }
header .meta { color: var(--muted); font-size: 0.85rem; }
nav.tabs { display: flex; gap: 0.25rem; border-bottom: 1px solid var(--border); margin-bottom: 1rem; }
nav.tabs button {
  border: none;
  background: none;
  color: var(--muted);
  font: inherit;
  padding: 0.5rem 1rem;
  cursor: pointer;
  border-bottom: 2px solid transparent;
}
nav.tabs button.active { color: var(--text); border-bottom-color: var(--accent); font-weight: 600; }
.panel {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 1rem;
  margin-bottom: 1rem;
}
table { border-collapse: collapse; width: 100%; }
th, td { text-align: left; padding: 0.4rem 0.75rem; border-bottom: 1px solid var(--border); }
th { color: var(--muted); font-weight: 600; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.03em; }
tr:last-child td { border-bottom: none; }
.table-wrap { overflow-x: auto; }
/* Both the cell and its header, or the value sits at one side of the column
   and its label at the other, and every number reads as belonging to the
   next heading along. */
.num { text-align: right; font-variant-numeric: tabular-nums; }
.badge {
  display: inline-block;
  padding: 0.05rem 0.55rem;
  border-radius: 999px;
  font-size: 0.78rem;
  font-weight: 600;
  white-space: nowrap;
}
.badge.ok { color: var(--ok); background: var(--ok-bg); }
.badge.error { color: var(--error); background: var(--error-bg); }
.badge.missing { color: var(--missing); background: var(--missing-bg); }
.badge.requires_aerocom,
.badge.requires_cosp { color: var(--accent); background: var(--bg); border: 1px solid var(--border); }
.badge.empty { color: var(--missing); background: var(--missing-bg); outline: 1px dashed var(--missing); outline-offset: -1px; }
.badge.neutral { color: var(--muted); background: var(--bg); border: 1px solid var(--border); }
.bar { display: flex; height: 8px; border-radius: 4px; overflow: hidden; background: var(--border); min-width: 120px; }
/* The status bar claims 120px, which squeezed the last column until the
   ISO timestamp wrapped onto a second line and the row lost its baseline. */
.nowrap { white-space: nowrap; }
.bar span.ok { background: var(--ok); }
.bar span.error { background: var(--error); }
.bar span.missing { background: var(--missing); }
.bar span.requires { background: var(--muted); }
details.subset { margin-bottom: 0.75rem; }
details.subset > summary {
  cursor: pointer;
  font-weight: 600;
  padding: 0.25rem 0;
}
.issue-list { margin: 0.5rem 0 0.5rem 0; padding-left: 1.25rem; }
.issue-list li { margin-bottom: 0.35rem; }
.issue-list .reason { color: var(--muted); font-size: 0.85rem; display: block; }
code, .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.85em; }
.scopeline { color: var(--muted); font-size: 0.85rem; margin-top: 0.25rem; word-break: break-all; }
.note { color: var(--muted); margin: 0 0 0.75rem 0; }
.filters { display: flex; flex-wrap: wrap; gap: 0.75rem; align-items: flex-end; }
.filters label { display: flex; flex-direction: column; gap: 0.2rem; font-size: 0.8rem; color: var(--muted); }
.filters select, .filters input {
  font: inherit;
  color: var(--text);
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 0.35rem 0.5rem;
  min-width: 9rem;
}
.filters .count { margin-left: auto; color: var(--muted); align-self: center; }
.cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(420px, 100%), 1fr)); gap: 1rem; }
.card {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 0.85rem;
  display: flex;
  flex-direction: column;
  gap: 0.5rem;
}
.card .card-head { display: flex; flex-wrap: wrap; align-items: center; gap: 0.5rem; }
.card .card-head .varname { font-weight: 600; word-break: break-all; }
.card .prov { color: var(--muted); font-size: 0.85rem; }
.card img { max-width: 100%; border: 1px solid var(--border); border-radius: 4px; background: #fff; }
.card .plots { display: flex; flex-direction: column; gap: 0.5rem; }
.card details summary { cursor: pointer; color: var(--muted); font-size: 0.85rem; }
.card .detail-body { font-size: 0.85rem; margin-top: 0.4rem; overflow-x: auto; }
.card .detail-body dt { color: var(--muted); float: left; clear: left; width: 7.5rem; }
.card .detail-body dd { margin-left: 8rem; word-break: break-all; }
.card .errbox {
  background: var(--error-bg);
  border-radius: 6px;
  padding: 0.5rem 0.75rem;
  font-size: 0.82rem;
  overflow-x: auto;
}
.card .errbox div { white-space: pre-wrap; }
.empty { color: var(--muted); text-align: center; padding: 2rem; }
.run h2 { font-size: 1.05rem; margin: 0 0 0.25rem 0; }
.run h3 { font-size: 0.95rem; margin: 1.25rem 0 0.4rem 0; }
.run p { margin: 0.4rem 0; }
.run td { vertical-align: top; }
.run .num { white-space: nowrap; }
.pnum {
  display: inline-block;
  min-width: 1.5rem;
  padding: 0.05rem 0.4rem;
  border-radius: 999px;
  text-align: center;
  font-size: 0.78rem;
  font-weight: 600;
  color: var(--missing);
  background: var(--missing-bg);
  cursor: help;
}
tr.unused td { color: var(--muted); }
tr.unused .pnum { color: var(--muted); background: var(--bg); }
.tip {
  position: fixed;
  z-index: 20;
  max-width: 22rem;
  padding: 0.35rem 0.6rem;
  border-radius: 6px;
  font-size: 0.8rem;
  color: var(--panel);
  background: var(--text);
  pointer-events: none;
}
.pmark { display: inline-block; white-space: nowrap; margin-right: 0.9rem; }
.bar span.accent { background: var(--accent); }
.share { display: flex; align-items: center; gap: 0.5rem; }
.share .bar { flex: 1; }
.cmd {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 0.8rem;
  white-space: pre-wrap;
  word-break: break-all;
  background: var(--bg);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 0.4rem 0.6rem;
  margin: 0.3rem 0 0.6rem 0;
}
button.disclose {
  border: none;
  background: none;
  padding: 0;
  color: var(--accent);
  font: inherit;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 0.85em;
  text-align: left;
  cursor: pointer;
}
button.disclose::before { content: "▸ "; }
button.disclose[aria-expanded="true"]::before { content: "▾ "; }
tr.step-detail td { background: var(--bg); }
tr.step-group td { font-weight: 600; padding-top: 14px; }
[hidden] { display: none !important; }
</style>
</head>
<body>
<header>
  <h1>CMOR Validation</h1>
  <span class="meta" id="site-meta"></span>
</header>
<nav class="tabs">
  <button id="tab-run" class="active">Run</button>
  <button id="tab-overview">Overview</button>
  <button id="tab-browse">Browse</button>
</nav>

<section id="view-run"></section>

<section id="view-overview" hidden>
  <p class="note">These reports cover every file in the output, for all the years run so far.</p>
  <div class="panel table-wrap" id="overview-table"></div>
  <div id="overview-subsets"></div>
</section>

<section id="view-browse" hidden>
  <div class="panel filters" id="browse-filters"></div>
  <div class="cards" id="browse-cards"></div>
  <div class="empty" id="browse-empty" hidden>No variables match the current filters.</div>
</section>

<script src="site_data.js"></script>
<script>
(function () {
  "use strict";
  var DATA = window.CMOR_VALIDATION_DATA || { subsets: [] };
  var STATUS_LABELS = {
    ok: "OK",
    error: "Error",
    missing: "Missing",
    empty: "Empty",
    mapped_elsewhere: "Mapped elsewhere",
    requires_aerocom: "Requires AeroCom",
    requires_cosp: "Requires COSP"
  };

  function el(tag, attrs, children) {
    var node = document.createElement(tag);
    Object.keys(attrs || {}).forEach(function (key) {
      if (key === "text") { node.textContent = attrs[key]; }
      else if (key === "html") { node.innerHTML = attrs[key]; }
      else { node.setAttribute(key, attrs[key]); }
    });
    (children || []).forEach(function (child) { node.appendChild(child); });
    return node;
  }

  function badge(status) {
    return el("span", { "class": "badge " + status, text: STATUS_LABELS[status] || status });
  }

  function subsetLabel(subset) {
    var scope = subset.scope || {};
    return [scope.model, scope.realm, scope.experiment, scope.frequency]
      .filter(Boolean).join(" · ") || subset.subset_id;
  }

  /* ---------------- Overview ---------------- */

  function progressBar(counts) {
    var expected = counts.expected_variables || 0;
    var mapped = counts.mapped_variables || 0;
    var errors = counts.variables_with_log_errors || 0;
    var missing = counts.missing_variables || 0;
    var ok = Math.max(expected - errors - missing, 0);
    var requires = counts.requires_diag_pack || 0;
    var total = Math.max(mapped, ok + errors + missing + requires, 1);
    var bar = el("div", { "class": "bar", title: ok + " ok / " + errors + " errors / " + missing + " missing / " + requires + " require AeroCom/COSP" });
    [["ok", ok], ["error", errors], ["missing", missing], ["requires", requires]].forEach(function (part) {
      if (part[1] > 0) {
        var span = el("span", { "class": part[0] });
        span.style.width = (100 * part[1] / total) + "%";
        bar.appendChild(span);
      }
    });
    return bar;
  }

  function renderOverviewTable() {
    var table = el("table");
    var head = el("tr");
    var NUMERIC = { Mapped: true, Expected: true, Produced: true, Errors: true, Missing: true };
    ["Subset", "Mapped", "Expected", "Produced", "Errors", "Missing", "Status", "Validated"].forEach(function (label) {
      head.appendChild(el("th", NUMERIC[label] ? { "class": "num", text: label } : { text: label }));
    });
    table.appendChild(el("thead", {}, [head]));
    var body = el("tbody");
    DATA.subsets.forEach(function (subset) {
      var counts = subset.counts || {};
      var row = el("tr");
      row.appendChild(el("td", { text: subsetLabel(subset) }));
      row.appendChild(el("td", { "class": "num", text: counts.mapped_variables != null ? counts.mapped_variables : "–" }));
      row.appendChild(el("td", { "class": "num", text: counts.expected_variables != null ? counts.expected_variables : "–" }));
      row.appendChild(el("td", { "class": "num", text: counts.produced_variables != null ? counts.produced_variables : "–" }));
      row.appendChild(el("td", { "class": "num", text: counts.variables_with_log_errors != null ? counts.variables_with_log_errors : "–" }));
      row.appendChild(el("td", { "class": "num", text: counts.missing_variables != null ? counts.missing_variables : "–" }));
      row.appendChild(el("td", {}, [progressBar(counts)]));
      row.appendChild(el("td", { "class": "nowrap", text: subset.generated_at || "–" }));
      body.appendChild(row);
    });
    table.appendChild(body);
    var wrap = document.getElementById("overview-table");
    wrap.textContent = "";
    if (DATA.subsets.length === 0) {
      wrap.appendChild(el("div", { "class": "empty", text: "No validation reports found yet. Run validate_cmor_output.py first." }));
    } else {
      wrap.appendChild(table);
    }
  }

  function issueItem(variable) {
    var item = el("li", {}, [el("span", { "class": "mono", text: variable.name })]);
    if (variable.error_lines.length > 0) {
      item.appendChild(el("span", { "class": "reason", text: variable.error_lines[0] }));
    }
    return item;
  }

  function renderOverviewSubsets() {
    var container = document.getElementById("overview-subsets");
    container.textContent = "";
    DATA.subsets.forEach(function (subset) {
      var scope = subset.scope || {};
      var errors = subset.variables.filter(function (v) { return v.status === "error"; });
      var missing = subset.variables.filter(function (v) { return v.status === "missing"; });
      var empty = subset.variables.filter(function (v) { return v.status === "empty"; });
      var requiresAeroCom = subset.variables.filter(function (v) { return v.status === "requires_aerocom"; });
      var requiresCosp = subset.variables.filter(function (v) { return v.status === "requires_cosp"; });
      var elsewhere = subset.mapped_elsewhere || [];
      var unmapped = subset.unmapped_requested_variables || [];
      var elsewhereMissing = elsewhere.filter(function (v) { return !v.found_in_output; });
      var body = el("div", { "class": "panel" });

      if (scope.source_id) {
        body.appendChild(el("div", { "class": "scopeline", text: "Source ID: " + scope.source_id }));
      }
      body.appendChild(el("div", { "class": "scopeline", text: "Output root: " + (scope.root_output_path || "unknown") }));
      body.appendChild(el("div", { "class": "scopeline", text: "Mapping YAML: " + (scope.yaml_path || "unknown") }));
      if (scope.ensemble_member) {
        body.appendChild(el("div", { "class": "scopeline", text: "Ensemble member: " + scope.ensemble_member }));
      }
      var diagPacks = subset.diag_packs || {};
      ["aerocom", "cosp"].forEach(function (pack) {
        if (!diagPacks[pack]) { return; }
        var state = diagPacks[pack];
        var detected = (state.detected_fields || []).join(", ") || "none";
        body.appendChild(el("div", {
          "class": "scopeline",
          text: pack + ": " + state.status + " (" + state.mode + ", source: " + state.source +
            ", detected fields: " + detected + ")"
        }));
      });

      if (errors.length > 0) {
        body.appendChild(el("h3", { text: "Variables with CMOR log errors (" + errors.length + ")" }));
        body.appendChild(el("ul", { "class": "issue-list" }, errors.map(issueItem)));
      }
      if (missing.length > 0) {
        body.appendChild(el("h3", { text: "Mapping exists but variable not written (" + missing.length + ")" }));
        body.appendChild(el("ul", { "class": "issue-list" }, missing.map(function (v) {
          var entry = el("li", {}, [el("span", { "class": "mono", text: v.name })]);
          if (v.missing_reason) {
            entry.appendChild(el("span", { "class": "reason", text: v.missing_reason }));
          }
          return entry;
        })));
      }
      var required = requiresAeroCom.concat(requiresCosp);
      if (required.length > 0) {
        body.appendChild(el("h3", { text: "Requires an inferred-off diagnostic package (" + required.length + ")" }));
        body.appendChild(el("ul", { "class": "issue-list" }, required.map(function (v) {
          var entry = el("li", {}, [el("span", { "class": "mono", text: v.name })]);
          entry.appendChild(el("span", {
            "class": "reason",
            text: "Status: " + v.status +
              "; source fields: " + ((v.diagnostic_source_fields || []).join(", ") || "none")
          }));
          return entry;
        })));
      }
      if (elsewhere.length > 0) {
        body.appendChild(el("h3", { text: "Mapped to another realm (" + elsewhere.length + ")" }));
        body.appendChild(el("ul", { "class": "issue-list" }, elsewhere.map(function (v) {
          var entry = el("li", {}, [el("span", { "class": "mono", text: v.variable })]);
          entry.appendChild(el("span", { "class": "reason", text: "Owner: " + v.owner_realms.join(", ") + (v.found_in_output ? "; found in shared output" : "; not found in shared output") }));
          return entry;
        })));
      }
      if (unmapped.length > 0) {
        body.appendChild(el("h3", { text: "No mapping exists for variable (" + unmapped.length + ")" }));
        body.appendChild(el("ul", { "class": "issue-list" }, unmapped.map(function (name) {
          return el("li", {}, [el("span", { "class": "mono", text: name })]);
        })));
      }
      if (empty.length > 0) {
        body.appendChild(el("h3", { text: "Produced but with zero-length dimensions (" + empty.length + ")" }));
        body.appendChild(el("ul", { "class": "issue-list" }, empty.map(function (v) {
          var entry = el("li", {}, [el("span", { "class": "mono", text: v.name })]);
          entry.appendChild(el("span", { "class": "reason", text: "Zero-length dimension(s): " + v.zero_dims.join(", ") }));
          return entry;
        })));
      }
      if ((subset.inspection_errors || []).length > 0) {
        body.appendChild(el("h3", { text: "File inspection errors (" + subset.inspection_errors.length + ")" }));
        body.appendChild(el("ul", { "class": "issue-list" }, subset.inspection_errors.map(function (item) {
          var entry = el("li", {}, [el("span", { "class": "mono", text: item.variable || "?" })]);
          entry.appendChild(el("span", { "class": "reason", text: item.error || "" }));
          return entry;
        })));
      }
      if (errors.length === 0 && missing.length === 0 && empty.length === 0 && unmapped.length === 0 && elsewhereMissing.length === 0 && (subset.inspection_errors || []).length === 0) {
        body.appendChild(el("p", { text: "No problems found in this subset." }));
      }

      var summaryText = subsetLabel(subset) + " — " + errors.length + " errors, " + missing.length + " missing";
      if (empty.length > 0) { summaryText += ", " + empty.length + " empty"; }
      if (requiresAeroCom.length > 0) { summaryText += ", " + requiresAeroCom.length + " requires AeroCom"; }
      if (requiresCosp.length > 0) { summaryText += ", " + requiresCosp.length + " requires COSP"; }
      if (elsewhere.length > 0) { summaryText += ", " + elsewhere.length + " mapped elsewhere"; }
      if (unmapped.length > 0) { summaryText += ", " + unmapped.length + " unmapped"; }
      var details = el("details", { "class": "subset" }, [
        el("summary", { text: summaryText }),
        body
      ]);
      container.appendChild(details);
    });
  }

  /* ---------------- Run ---------------- */

  var OUTCOME_BADGE = { "ok": "ok", "reported problems": "missing", "warning": "missing" };

  /* The causes build_validation_html.py counts problems under, in the words
     the Run view reports them in: one variable or file, then several. A
     problem's type number is its place in this list, so it is the same in
     every report. */
  var PROBLEM_KINDS = [
    ["cmor_error", "variable with a CMOR error", "variables with a CMOR error"],
    ["field_absent", "variable without its source field in the time series", "variables without their source field in the time series"],
    ["other_stream", "variable with its source field in another history stream", "variables with their source field in another history stream"],
    ["no_stream", "variable with no history stream declared", "variables with no history stream declared"],
    ["no_source_field", "variable whose mapping names no source field", "variables whose mapping names no source field"],
    ["step_log", "variable not written, for a reason in the step log", "variables not written, for a reason in the step log"],
    ["not_written", "variable not written", "variables not written"],
    ["absent_from_other_realm", "variable owned by another realm and absent", "variables owned by another realm and absent"],
    ["redundant_files", "redundant file", "redundant files"],
    ["unreadable_files", "unreadable file", "unreadable files"]
  ];

  function outcomeBadge(step) {
    var label = step.outcome || "unknown";
    var kind = OUTCOME_BADGE[label] || (label.indexOf("FAILED") === 0 ? "error" : "neutral");
    return el("span", { "class": "badge " + kind, text: label });
  }

  function duration(seconds) {
    if (seconds == null) { return "–"; }
    if (seconds < 60) { return seconds.toFixed(1) + " s"; }
    var minutes = Math.round(seconds / 60);
    if (minutes < 60) { return minutes + " min"; }
    return Math.floor(minutes / 60) + " h " + (minutes % 60) + " min";
  }

  function workerSeconds(step) { return (step.seconds || 0) * (step.workers || 1); }

  function hours(seconds) {
    var value = seconds / 3600;
    if (value === 0) { return "0"; }
    return value < 0.05 ? "<0.1" : value.toFixed(1);
  }

  function subsetForStep(run, step) {
    if (step.stage !== "validate") { return null; }
    return subsetOfStep(run, step);
  }

  // The validation report of a step's realm and frequency.
  function subsetOfStep(run, step) {
    var found = null;
    DATA.subsets.forEach(function (subset) {
      var scope = subset.scope || {};
      if (scope.realm === step.realm && scope.frequency === step.frequency &&
          (!run.experiment || scope.experiment === run.experiment)) {
        found = subset;
      }
    });
    return found;
  }

  /* The one tooltip of the page. It is placed against the viewport, so a
     scrolling table cannot cut it off. */
  var tip = el("div", { "class": "tip", role: "tooltip", hidden: "" });
  document.body.appendChild(tip);

  function showTip(target) {
    tip.textContent = target.getAttribute("data-tip");
    tip.hidden = false;
    var box = target.getBoundingClientRect();
    var left = Math.min(box.left, window.innerWidth - tip.offsetWidth - 8);
    var top = box.bottom + 6;
    if (top + tip.offsetHeight > window.innerHeight) { top = box.top - tip.offsetHeight - 6; }
    tip.style.left = Math.max(8, left) + "px";
    tip.style.top = top + "px";
  }

  function hideTip() { tip.hidden = true; }
  window.addEventListener("scroll", hideTip, true);

  /* A problem type, such as "type2". Pointing at it or tabbing to it says what it is. */
  function problemType(number, title) {
    var label = "type" + number;
    var node = el("span", { "class": "pnum", tabindex: "0", "data-tip": title,
      "aria-label": label + ": " + title, text: label });
    node.addEventListener("mouseenter", function () { showTip(node); });
    node.addEventListener("focus", function () { showTip(node); });
    node.addEventListener("mouseleave", hideTip);
    node.addEventListener("blur", hideTip);
    return node;
  }

  /* One count and type for each problem a subset has, such as "6 of type2". */
  function problemMarks(counts) {
    var marks = [];
    PROBLEM_KINDS.forEach(function (kind, index) {
      var count = counts[kind[0]] || 0;
      if (count === 0) { return; }
      var words = count + " " + (count === 1 ? kind[1] : kind[2]);
      marks.push(el("span", { "class": "pmark" }, [
        document.createTextNode(count + " of "),
        problemType(index + 1, words)
      ]));
    });
    return marks;
  }

  function reportedCell(run, step) {
    var subset = subsetForStep(run, step);
    if (subset) { return el("td", {}, problemMarks(subset.problem_counts || {})); }
    if ((step.outcome || "").indexOf("FAILED") === 0) {
      return el("td", { text: "The end of its log is under the step." });
    }
    return el("td", { text: step.note || writtenText(run, step) });
  }

  // How many of the variables a CMOR step should write are in the output, from
  // the validation report of the same realm and frequency.
  function writtenText(run, step) {
    if (step.stage !== "cmor" && step.stage !== "fx") { return ""; }
    var counts = (subsetOfStep(run, step) || {}).counts || {};
    if (!counts.expected_variables) { return ""; }
    return (counts.produced_variables || 0) + " of " + counts.expected_variables + " variables written";
  }

  function numCell(text) { return el("td", { "class": "num", text: text }); }

  function headRow(labels, numeric) {
    var row = el("tr");
    labels.forEach(function (label) {
      row.appendChild(el("th", numeric[label] ? { "class": "num", text: label } : { text: label }));
    });
    return el("thead", {}, [row]);
  }

  var STAGE_ORDER = ["timeseries", "fx", "cmor", "validate"];

  function stageTable(steps) {
    var order = [];
    var byStage = {};
    var total = 0;
    steps.forEach(function (step) {
      if (!byStage[step.stage]) {
        byStage[step.stage] = { steps: 0, seconds: 0, workerSeconds: 0, workers: {} };
        order.push(step.stage);
      }
      var stage = byStage[step.stage];
      stage.steps += 1;
      stage.seconds += step.seconds || 0;
      stage.workerSeconds += workerSeconds(step);
      stage.workers[step.workers || 1] = true;
      total += step.seconds || 0;
    });
    order.sort(function (a, b) { return byStage[b].seconds - byStage[a].seconds; });
    var numeric = { Steps: true, Workers: true, Time: true, "Worker hours": true };
    var table = el("table", {}, [headRow(["Stage", "Steps", "Workers", "Time", "Worker hours", "Share of the time"], numeric)]);
    var body = el("tbody");
    order.forEach(function (name) {
      var stage = byStage[name];
      var percent = total > 0 ? 100 * stage.seconds / total : 0;
      var fill = el("span", { "class": "accent" });
      fill.style.width = percent + "%";
      var row = el("tr", {}, [
        el("td", { text: name }),
        numCell(stage.steps),
        numCell(Object.keys(stage.workers).join(", ")),
        numCell(duration(stage.seconds)),
        numCell(hours(stage.workerSeconds)),
        el("td", {}, [el("div", { "class": "share" }, [
          el("div", { "class": "bar" }, [fill]),
          el("span", { "class": "num", text: percent.toFixed(0) + "%" })
        ])])
      ]);
      body.appendChild(row);
    });
    table.appendChild(body);
    return table;
  }

  function problemSummary(run, steps) {
    var validated = 0;
    var withProblems = 0;
    var totals = {};
    steps.forEach(function (step) {
      var subset = subsetForStep(run, step);
      if (!subset) { return; }
      validated += 1;
      var counts = subset.problem_counts || {};
      if (Object.keys(counts).length > 0) { withProblems += 1; }
      PROBLEM_KINDS.forEach(function (kind) {
        totals[kind[0]] = (totals[kind[0]] || 0) + (counts[kind[0]] || 0);
      });
    });
    if (validated === 0) {
      return el("p", { text: "No validation report matches a step of this run." });
    }
    // Every type is listed, so that a type number means the same in every run.
    var body = el("tbody");
    PROBLEM_KINDS.forEach(function (kind, index) {
      var count = totals[kind[0]] || 0;
      body.appendChild(el("tr", count === 0 ? { "class": "unused" } : {}, [
        el("td", {}, [problemType(index + 1, kind[2])]),
        el("td", { text: kind[2].charAt(0).toUpperCase() + kind[2].slice(1) }),
        numCell(count)
      ]));
    });
    var table = el("table", {}, [headRow(["Type", "Problem", "In this run"], { "In this run": true }), body]);
    return el("div", {}, [
      el("p", { text: withProblems === 0
        ? "None of the " + validated + " validated realm and frequency pairs has a problem."
        : withProblems + " of " + validated + " validated realm and frequency pairs have problems." }),
      el("div", { "class": "table-wrap" }, [table]),
      el("p", { "class": "scopeline", text: "The step table gives how many variables or files have each type of problem. The Overview tab lists the variables." })
    ]);
  }

  function stepDetail(step) {
    var cell = el("td", { colspan: "6" });
    cell.appendChild(el("div", { "class": "scopeline", text: "Started " + (step.started || "unknown") + ", finished " + (step.finished || "unknown") }));
    cell.appendChild(el("div", { "class": "scopeline", text: "Log: " + (step.log || "unknown") }));
    if ((step.log_tail || []).length > 0) {
      cell.appendChild(el("div", { "class": "scopeline", text: "Last lines of the log" }));
      cell.appendChild(el("div", { "class": "cmd", text: step.log_tail.join("\\n") }));
    }
    return el("tr", { "class": "step-detail", hidden: "" }, [cell]);
  }

  function stepTable(run, steps) {
    var numeric = { Workers: true, Time: true, "Worker hours": true };
    var table = el("table", {}, [headRow(["Step", "Result", "Workers", "Time", "Worker hours", "What it reported"], numeric)]);
    var body = el("tbody");
    // The steps are grouped by stage, and keep the order they ran in within a stage.
    var stages = STAGE_ORDER.slice();
    steps.forEach(function (step) {
      if (stages.indexOf(step.stage) < 0) { stages.push(step.stage); }
    });
    stages.forEach(function (stage) {
      var inStage = steps.filter(function (step) { return step.stage === stage; });
      if (inStage.length === 0) { return; }
      var seconds = inStage.reduce(function (sum, step) { return sum + (step.seconds || 0); }, 0);
      body.appendChild(el("tr", { "class": "step-group" }, [el("td", { colspan: "6",
        text: stage + " · " + inStage.length + (inStage.length === 1 ? " step · " : " steps · ") + duration(seconds) })]));
      inStage.forEach(function (step) { addStepRows(run, body, step); });
    });
    table.appendChild(body);
    return table;
  }

  function addStepRows(run, body, step) {
    var toggle = el("button", { "class": "disclose", type: "button", "aria-expanded": "false", text: step.key });
    var detail = stepDetail(step);
    toggle.addEventListener("click", function () {
      detail.hidden = !detail.hidden;
      toggle.setAttribute("aria-expanded", String(!detail.hidden));
    });
    body.appendChild(el("tr", {}, [
      el("td", { "class": "nowrap" }, [toggle]),
      el("td", {}, [outcomeBadge(step)]),
      numCell(step.workers || 1),
      numCell(duration(step.seconds)),
      numCell(hours(workerSeconds(step))),
      reportedCell(run, step)
    ]));
    body.appendChild(detail);
  }

  function tally(steps) {
    var counts = { ok: 0, reported: 0, warned: 0, failed: 0 };
    steps.forEach(function (step) {
      if (step.outcome === "ok") { counts.ok += 1; }
      else if (step.outcome === "reported problems") { counts.reported += 1; }
      else if (step.outcome === "warning") { counts.warned += 1; }
      else { counts.failed += 1; }
    });
    return steps.length + " steps: " + counts.ok + " ok, " + counts.reported + " reported problems, " +
      counts.warned + " with warnings, " + counts.failed + " failed";
  }

  function runPeriod(run) { return run.period ? "Years " + run.period : "Every year present"; }

  function runPanel(run) {
    var steps = run.steps || [];
    var seconds = steps.reduce(function (sum, step) { return sum + (step.seconds || 0); }, 0);
    var workerTotal = steps.reduce(function (sum, step) { return sum + workerSeconds(step); }, 0);
    var panel = el("div", { "class": "panel run" });
    var title = [runPeriod(run), run.experiment, run.case].filter(Boolean).join(" · ");
    panel.appendChild(el("h2", { text: title }));
    panel.appendChild(el("p", { text: tally(steps) + ". " + duration(seconds) + " in all, " + hours(workerTotal) + " worker hours." }));
    panel.appendChild(el("div", { "class": "scopeline", text: "Case: " + (run.case_dir || "unknown") }));
    panel.appendChild(el("div", { "class": "scopeline", text: "Output: " + (run.outdir || "unknown") }));
    panel.appendChild(el("div", { "class": "scopeline", text: [
      "Data version: " + (run.data_version || "unknown"),
      run.variant_label ? "member " + run.variant_label : "",
      run.model_res ? "resolution " + run.model_res : ""
    ].filter(Boolean).join(" · ") }));

    panel.appendChild(el("h3", { text: "Time by stage" }));
    panel.appendChild(el("div", { "class": "table-wrap" }, [stageTable(steps)]));
    panel.appendChild(el("p", { "class": "scopeline", text: "Worker hours are the time of a step multiplied by its worker processes." }));

    panel.appendChild(el("h3", { text: "Reported problems" }));
    panel.appendChild(problemSummary(run, steps));

    panel.appendChild(el("h3", { text: "Steps" }));
    panel.appendChild(el("div", { "class": "table-wrap" }, [stepTable(run, steps)]));
    panel.appendChild(el("p", { "class": "scopeline", text: "Select a step to see when it ran and where its log is." }));

    if ((run.skipped || []).length > 0) {
      panel.appendChild(el("h3", { text: "Not run" }));
      panel.appendChild(el("ul", { "class": "issue-list" }, run.skipped.map(function (reason) {
        return el("li", { text: reason });
      })));
    }

    panel.appendChild(el("h3", { text: "How it was started" }));
    (run.invocations || []).forEach(function (invocation) {
      panel.appendChild(el("div", { "class": "scopeline", text: "Started " + invocation.started +
        (invocation.finished ? ", finished " + invocation.finished : ", not finished") }));
      if (invocation.command) {
        panel.appendChild(el("div", { "class": "cmd", text: invocation.command }));
      }
    });
    return panel;
  }

  function renderRuns() {
    var container = document.getElementById("view-run");
    container.textContent = "";
    var runs = DATA.runs || [];
    if (runs.length === 0) {
      container.appendChild(el("div", { "class": "panel empty", text: "No run report found. run_reference_case.py writes one for each period it is run over." }));
      return;
    }
    var panels = runs.map(function (run, index) {
      var panel = runPanel(run);
      panel.id = "run-" + index;
      return panel;
    });
    // A run's panel is longer than the window, so the runs are listed first.
    if (runs.length > 1) {
      var links = el("p", {}, [document.createTextNode(runs.length + " runs are on this page: ")]);
      runs.forEach(function (run, index) {
        var link = el("a", { href: "#run-" + index, text: runPeriod(run) });
        link.addEventListener("click", function (event) {
          event.preventDefault();
          panels[index].scrollIntoView();
        });
        if (index > 0) { links.appendChild(document.createTextNode(" · ")); }
        links.appendChild(link);
      });
      container.appendChild(el("div", { "class": "panel run" }, [links]));
    }
    panels.forEach(function (panel) { container.appendChild(panel); });
  }

  /* ---------------- Browse ---------------- */

  var filters = { model: "", experiment: "", frequency: "", realm: "", status: "", search: "" };

  function scopeValues(key) {
    var values = {};
    DATA.subsets.forEach(function (subset) {
      var value = (subset.scope || {})[key];
      if (value) { values[value] = true; }
    });
    return Object.keys(values).sort();
  }

  function renderFilters() {
    var container = document.getElementById("browse-filters");
    container.textContent = "";
    [["model", "Model"], ["experiment", "Experiment"], ["frequency", "Frequency"], ["realm", "Realm"]].forEach(function (pair) {
      var key = pair[0];
      var select = el("select");
      select.appendChild(el("option", { value: "", text: "All" }));
      scopeValues(key).forEach(function (value) {
        select.appendChild(el("option", { value: value, text: value }));
      });
      select.value = filters[key];
      select.addEventListener("change", function () { filters[key] = select.value; renderCards(); });
      container.appendChild(el("label", {}, [document.createTextNode(pair[1]), select]));
    });

    var statusSelect = el("select");
    [
      ["", "All"],
      ["ok", "OK"],
      ["error", "Error"],
      ["missing", "Missing"],
      ["empty", "Empty"],
      ["requires_aerocom", "Requires AeroCom"],
      ["requires_cosp", "Requires COSP"],
      ["mapped_elsewhere", "Mapped elsewhere"]
    ].forEach(function (pair) {
      statusSelect.appendChild(el("option", { value: pair[0], text: pair[1] }));
    });
    statusSelect.value = filters.status;
    statusSelect.addEventListener("change", function () { filters.status = statusSelect.value; renderCards(); });
    container.appendChild(el("label", {}, [document.createTextNode("Status"), statusSelect]));

    var search = el("input", { type: "search", placeholder: "e.g. clt or tas_tavg" });
    search.value = filters.search;
    search.addEventListener("input", function () { filters.search = search.value.trim().toLowerCase(); renderCards(); });
    container.appendChild(el("label", {}, [document.createTextNode("Variable"), search]));

    container.appendChild(el("span", { "class": "count", id: "browse-count" }));
  }

  function matchingRows() {
    var rows = [];
    DATA.subsets.forEach(function (subset) {
      var scope = subset.scope || {};
      if (filters.model && scope.model !== filters.model) { return; }
      if (filters.experiment && scope.experiment !== filters.experiment) { return; }
      if (filters.frequency && scope.frequency !== filters.frequency) { return; }
      if (filters.realm && scope.realm !== filters.realm) { return; }
      subset.variables.forEach(function (variable) {
        if (filters.status && variable.status !== filters.status) { return; }
        if (filters.search && variable.name.toLowerCase().indexOf(filters.search) === -1) { return; }
        rows.push({ subset: subset, variable: variable });
      });
    });
    return rows;
  }

  function provenanceText(prov) {
    if (!prov) { return "No mapping entry found in YAML."; }
    var parts = [];
    if (prov.formula) {
      parts.push("Derived from " + prov.formula);
    } else if ((prov.source_model_vars || []).length > 0) {
      parts.push("From model variable " + prov.source_model_vars.join(", "));
    }
    if (prov.units) { parts.push("units: " + prov.units); }
    if (prov.regrid_method) { parts.push("regrid: " + prov.regrid_method); }
    return parts.join(" — ") || "No source information.";
  }

  function variableCard(subset, variable) {
    var card = el("div", { "class": "card" });
    var head = el("div", { "class": "card-head" }, [
      el("span", { "class": "varname", text: variable.name }),
      badge(variable.status),
      el("span", { "class": "badge neutral", text: subsetLabel(subset) })
    ]);
    card.appendChild(head);
    if (variable.status === "mapped_elsewhere") {
      card.appendChild(
        el("div", {
          "class": "prov",
          text: "Mapping owner: " + (variable.mapping_owner || []).join(", ")
        })
      );
      card.appendChild(
        el("div", {
          "class": "prov",
          text: variable.found_in_output
            ? "Found in shared output."
            : "Not found in shared output."
        })
      );
    } else {
      card.appendChild(el("div", { "class": "prov", text: provenanceText(variable.provenance) }));
      if ((variable.diagnostic_packs || []).length > 0) {
        card.appendChild(el("div", { "class": "prov", text:
          "Diagnostic packages: " + variable.diagnostic_packs.join(", ") +
          "; source fields: " + ((variable.diagnostic_source_fields || []).join(", ") || "none")
        }));
      }
      if (variable.missing_reason) {
        card.appendChild(el("div", { "class": "errbox" }, [
          el("div", { text: variable.missing_reason })
        ]));
      }
    }

    if (variable.error_lines.length > 0 || (variable.zero_dims || []).length > 0) {
      var errbox = el("div", { "class": "errbox" });
      (variable.zero_dims || []).forEach(function (dim) {
        errbox.appendChild(el("div", { text: "Produced file has zero-length dimension: " + dim }));
      });
      variable.error_lines.forEach(function (line) {
        errbox.appendChild(el("div", { text: line }));
      });
      card.appendChild(errbox);
    }

    var plots = el("div", { "class": "plots" });
    [["timeseries_plot", "Time series"], ["map_plot", "Time-mean map"], ["zonal_plot", "Zonal mean"]].forEach(function (pair) {
      var href = variable[pair[0]];
      if (!href) { return; }
      var img = el("img", { src: encodeURI(href), loading: "lazy", alt: pair[1] + " for " + variable.name });
      plots.appendChild(el("a", { href: encodeURI(href), target: "_blank", rel: "noopener" }, [img]));
    });
    if (plots.children.length > 0) {
      // Plots limited to some years say so, or they read as the whole run.
      if (subset.plot_years) {
        var first = subset.plot_years[0];
        var last = subset.plot_years[1];
        var years = first === last ? "year " + first : "years " + first + "-" + last;
        card.appendChild(el("div", { "class": "prov", text: "The plots cover " + years + " only." }));
      }
      card.appendChild(plots);
    }
    else if (variable.produced) {
      card.appendChild(el("div", { "class": "prov", text: "No plots generated for this variable." }));
    }

    var dl = el("dl", {}, []);
    function detailRow(label, value) {
      if (!value || (Array.isArray(value) && value.length === 0)) { return; }
      dl.appendChild(el("dt", { text: label }));
      dl.appendChild(el("dd", { "class": "mono", text: Array.isArray(value) ? value.join("; ") : value }));
    }
    detailRow("Dimensions", variable.dims);
    detailRow("Grids", variable.grid_types);
    detailRow("Sample file", variable.sample_path);
    detailRow("Output files", variable.output_files);
    detailRow("Source fields not in the time series", variable.fields_absent);
    detailRow("History files read", variable.include_patterns);
    if (variable.provenance && variable.provenance.description) {
      detailRow("Description", variable.provenance.description);
    }
    if (dl.children.length > 0) {
      card.appendChild(el("details", {}, [
        el("summary", { text: "Details" }),
        el("div", { "class": "detail-body" }, [dl])
      ]));
    }
    return card;
  }

  function renderCards() {
    var rows = matchingRows();
    var container = document.getElementById("browse-cards");
    container.textContent = "";
    rows.forEach(function (row) {
      container.appendChild(variableCard(row.subset, row.variable));
    });
    document.getElementById("browse-empty").hidden = rows.length > 0;
    var count = document.getElementById("browse-count");
    if (count) { count.textContent = rows.length + " variable" + (rows.length === 1 ? "" : "s"); }
  }

  /* ---------------- Tabs and init ---------------- */

  var TABS = ["run", "overview", "browse"];
  function showTab(name) {
    TABS.forEach(function (tab) {
      document.getElementById("view-" + tab).hidden = tab !== name;
      document.getElementById("tab-" + tab).classList.toggle("active", tab === name);
    });
  }
  TABS.forEach(function (tab) {
    document.getElementById("tab-" + tab).addEventListener("click", function () { showTab(tab); });
  });

  var totalVars = DATA.subsets.reduce(function (sum, subset) { return sum + subset.variables.length; }, 0);
  document.getElementById("site-meta").textContent =
    DATA.subsets.length + " validation subset" + (DATA.subsets.length === 1 ? "" : "s") +
    " · " + totalVars + " variable entries · built " + (DATA.built_at || "unknown");

  renderOverviewTable();
  renderOverviewSubsets();
  renderRuns();
  renderFilters();
  renderCards();
})();
</script>
</body>
</html>
"""


def sync_plots(report: dict[str, Any], reports_dir: Path, html_dir: Path) -> int:
    """Copy one subset's plot images into the HTML directory; returns the count copied.

    Only files that are missing or older at the destination are copied, so
    rebuilding an unchanged site is cheap.
    """
    subset_id = report["subset_id"]
    copied = 0
    for kind_paths in (report.get("plots") or {}).values():
        if not isinstance(kind_paths, dict):
            continue
        for plot_path in kind_paths.values():
            if not plot_path or Path(plot_path).is_absolute():
                continue
            source = reports_dir / subset_id / plot_path
            dest = html_dir / subset_id / plot_path
            if not source.is_file():
                logger.warning("Referenced plot not found: %s", source)
                continue
            if dest.is_file() and dest.stat().st_mtime >= source.stat().st_mtime:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest)
            copied += 1
    return copied


def build_site(reports_dir: str | Path, html_dir: str | Path | None = None) -> Path:
    """Build (or rebuild) the static site; returns the path to index.html."""
    reports_dir = Path(reports_dir).expanduser().resolve()
    html_dir = Path(html_dir).expanduser().resolve() if html_dir else reports_dir
    html_dir.mkdir(parents=True, exist_ok=True)
    subsets = collect_reports(reports_dir)
    if not subsets:
        logger.warning("No validation_summary.json files found under %s", reports_dir)
    if html_dir != reports_dir:
        copied = sum(sync_plots(report, reports_dir, html_dir) for report in subsets)
        logger.info("Copied %d plot file(s) into %s", copied, html_dir)
    # A run report in a separate page directory replaces the one of the same
    # period beside the validation reports.
    by_period = {run.get("period"): run for run in collect_run_reports(reports_dir)}
    if html_dir != reports_dir:
        by_period.update(
            (run.get("period"), run) for run in collect_run_reports(html_dir)
        )
    runs = sorted(by_period.values(), key=_first_year)
    data = build_site_data(subsets, runs)
    write_site_data(data, html_dir / DATA_FILENAME)
    index_path = html_dir / INDEX_FILENAME
    index_path.write_text(INDEX_HTML, encoding="utf-8")
    logger.info(
        "Built HTML interface with %d subset(s) and %d run report(s) at %s",
        len(subsets),
        len(runs),
        index_path,
    )
    return index_path


def main() -> int:
    """Run the HTML builder from the command line."""
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    reports_dir = resolve_reports_dir(args.root_output_path, args.reports_dir)
    index_path = build_site(reports_dir, args.html_dir)
    print(f"HTML interface written to {index_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
