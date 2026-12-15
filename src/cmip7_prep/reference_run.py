"""Plan a full-chain run over one archived case, for every realm.

This is the planning half of ``scripts/run_reference_case.py``: it works out
which commands a complete run needs, in which order, without running anything.
Keeping it here rather than in the script means the plan can be tested, and
printed for inspection before a long run is started.

The archive layout assumed is CIME's short-term archive:

    <case-dir>/<component>/hist/     history files, one component per realm
    <case-dir>/<component>/proc/...  where processed output conventionally goes

though the output root is given separately, so a run never has to write back
into an archive it may not own.
"""

from __future__ import annotations

import datetime as dt
import glob
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping as TMapping, Sequence

from .grids import MODEL_RESOLUTIONS
from .include_patterns import all_include_patterns, load_include_patterns
from .mapping_compat import Mapping
from .regrid_maps import load_regrid_maps, resolve_by_resolution
from .time_windows import YEARS_NEEDED, needs_years, year_range

# Which component directory holds each realm's history files.  Mirrors
# REALM_COMPONENT_MAP in scripts/cmor_driver.py.
REALM_COMPONENT = {
    "atmos": "atm",
    "aerosol": "atm",
    "atmosChem": "atm",
    "land": "lnd",
    "ocean": "ocn",
    "ocnBgchem": "ocn",
    "seaIce": "ice",
    "landIce": "glc",
}

# The ice sheet to process when a realm is per-ice-sheet and none was named.
DEFAULT_ICE_SHEET = "gris"

STAGES = ("timeseries", "fx", "cmor", "validate")

# Frequencies are processed coarsest first, so the cheapest and most used
# output exists soonest.  Alphabetical order would put 'day' before 'mon' and
# '1hr' first of all, leaving the monthly output until last.
FREQUENCY_ORDER = ("yr", "mon", "day", "6hr", "3hr", "1hr")

# The steps run with the interpreter running this, not whatever "python" means
# on PATH: that keeps every stage in the environment the run was started from,
# and works when the runner was invoked as python3 or by absolute path.
PYTHON = sys.executable or "python"

# CMORization gets its own worker count rather than sharing the timeseries
# one.  Both stages spread work over processes, but a CMOR worker holds one
# variable's regridded arrays for the window being written, around 350 MB for a
# ten-year window, while a timeseries worker only reads files.
CMOR_WORKERS = 4

# Plotting has its own count as well. A plot worker reads one variable's files
# and keeps only the averaged field, so its memory is not that of a CMOR
# worker. validate_cmor_output.py logs the peak of the largest one.
PLOT_WORKERS = 4


@dataclass
class Step:
    """One command the run will execute.

    ``key`` identifies the step in the final report; ``realm`` and ``frequency``
    are carried so a failure can be attributed without parsing the command.
    ``workers`` is the number of worker processes the command starts, or None
    for a step that runs in one process.
    """

    key: str
    stage: str
    realm: str
    command: list[str]
    frequency: str | None = None
    log_name: str = ""
    workers: int | None = None

    def __post_init__(self) -> None:
        if not self.log_name:
            self.log_name = f"{self.key}.log"


@dataclass
class Plan:
    """A complete run: its steps, and the directories they use."""

    steps: list[Step] = field(default_factory=list)
    timeseries_root: Path | None = None
    cmor_root: Path | None = None
    skipped: list[str] = field(default_factory=list)

    def for_stage(self, stage: str) -> list[Step]:
        """Return the steps belonging to one stage."""
        return [step for step in self.steps if step.stage == stage]


def env_run_path(case_dir: os.PathLike | str) -> Path:
    """Return where an archived case keeps its env_run.xml.

    The archive holds the case directory under the case's own name, as
    <case-dir>/<case name>/env_run.xml.
    """
    case_dir = Path(case_dir)
    return case_dir / case_dir.name / "env_run.xml"


def realms_for(model: str) -> list[str]:
    """Return the realms a model's include-pattern table declares."""
    return list(load_include_patterns(model))


def frequencies_for(model: str, realm: str) -> list[str]:
    """Return the frequencies declared for one model and realm, coarsest first.

    The order is the order a run will process them in, so it is chosen rather
    than alphabetical: see FREQUENCY_ORDER.
    """
    declared = load_include_patterns(model)[realm]
    known = [f for f in FREQUENCY_ORDER if f in declared]
    rest = sorted(f for f in declared if f not in FREQUENCY_ORDER)
    return known + rest


def written_frequencies(
    case_dir: os.PathLike | str,
    model: str,
    realm: str,
    frequencies: Sequence[str],
    ice_sheet: str | None = None,
) -> list[str]:
    """Return those frequencies the case actually wrote history files for.

    A table declares every frequency a realm *can* produce, but a given run
    writes only the streams it was configured for.  Planning a CMORization step
    for a frequency with no history files behind it guarantees a failure that
    says nothing about the code, so those frequencies are dropped from the plan
    instead.
    """
    inputdir = history_dir(case_dir, realm)
    written = []
    for frequency in frequencies:
        patterns = all_include_patterns(model, realm, ice_sheet, None, [frequency])
        if any(
            glob.glob(os.path.join(inputdir, f"*{pattern}*")) for pattern in patterns
        ):
            written.append(frequency)
    return written


def history_dir(case_dir: os.PathLike | str, realm: str) -> Path:
    """Return the history directory holding one realm's output."""
    component = REALM_COMPONENT[realm]
    return Path(case_dir) / component / "hist"


def source_id_for_resolution(model: str, model_res: str) -> str:
    """Return the dataset source ID CMOR writes for one model resolution."""
    dataset = load_regrid_maps(model).get("dataset") or {}
    configured = dataset.get("source_ids")
    # A resolution absent from 'source_ids' now stops the run before any work,
    # saying to add one to data/<model>_grids.yaml.
    if isinstance(configured, dict) and configured and model_res not in configured:
        raise ValueError(
            f"No output source_id configured for model={model!r}, "
            f"resolution={model_res!r}; add one under 'dataset: source_ids' in "
            f"data/{model}_grids.yaml, which names "
            f"{', '.join(sorted(configured))}"
        )
    default_source_id = dataset.get("default_source_id") or dataset.get(
        "base_source_id"
    )
    source_id = resolve_by_resolution(
        dataset.get("source_ids"),
        model_res,
        default_source_id,
    )
    if not isinstance(source_id, str) or not source_id:
        raise ValueError(
            f"No output source_id configured for model={model!r}, "
            f"resolution={model_res!r}"
        )
    return source_id


def selected_variables_for(
    model: str,
    realm: str,
    frequency: str,
    variables: Sequence[str] | TMapping[str, Sequence[str]] | None,
) -> list[str] | None:
    """Return the requested branded variables owned by one realm/frequency."""
    if variables is None:
        return None
    requested = (
        variables.get(frequency, ()) if isinstance(variables, TMapping) else variables
    )
    mapping = Mapping.from_packaged_default(f"{model}_to_cmip7_{realm}.yaml")
    available = set(mapping.iter_variable_names(frequency))
    return [variable for variable in requested if variable in available]


def build_plan(
    case_dir: os.PathLike | str,
    outdir: os.PathLike | str,
    *,
    model: str,
    realms: Sequence[str] | None = None,
    frequencies: Sequence[str] | None = None,
    years: str | None = None,
    stages: Sequence[str] = STAGES,
    model_res: str | None = None,
    experiment: str,
    data_version: str,
    ts_workers: int = 4,
    cmor_workers: int = CMOR_WORKERS,
    ice_sheet: str | None = None,
    overwrite_timeseries: bool = False,
    variant_label: str | None = None,
    tables_root: os.PathLike | str | None = None,
    plots: bool = False,
    html: bool = False,
    max_plots: int | None = None,
    plot_years: str | None = None,
    plot_workers: int = PLOT_WORKERS,
    variables: Sequence[str] | TMapping[str, Sequence[str]] | None = None,
    refresh_full_validation: bool = False,
    enforce_diag_packs: Sequence[str] | None = None,
    scripts_dir: os.PathLike | str = "scripts",
) -> Plan:
    """Return the full plan for one reference-case run.

    ``realms`` of None takes every realm the model declares; a realm whose
    history directory is absent is recorded in ``Plan.skipped`` rather than
    failing the run, since an archived case need not hold every component.

    ``model_res`` is the resolution the case was run at, named by its
    atmosphere grid.  Every realm needs it, because it identifies the case;
    the grid a realm regrids from is derived from it.

    ``ts_workers`` applies to time series generation and ``cmor_workers`` to
    CMORization; see CMOR_WORKERS for why they are counted separately.

    ``variant_label`` and ``tables_root`` are passed to CMORization unchanged,
    so the same command can produce output for submission rather than only
    exercising the chain.  ``tables_root`` also goes to gen_timeseries.py,
    because the CMOR table is what says a variable is on model levels and so
    needs surface pressure collected for it.

    ``plots`` and ``html`` ask validation for figures and a browsable index of
    them, which is how a person judges whether the output is sensible rather
    than merely complete.

    ``plot_years`` limits the plots to a range of years, spelled
    ``first:last``. A plot reads every year it covers, so a short range makes
    plotting a long run affordable. Validation itself still covers every year.

    ``plot_workers`` is the number of processes that draw plots. Each draws the
    plots of one variable at a time.

    ``refresh_full_validation`` validates all variables in each selected
    realm and frequency, even when generation is limited by ``variables``.

    ``enforce_diag_packs`` passes package-enforcement choices to every NorESM
    validation step.  With no option, package state is inferred from GenTS
    time-series files.

    ``years`` is passed through to gen_timeseries.py as ``--years-spec`` and so
    uses its format, ``first:last:increment``.

    ``data_version`` is the vYYYYMMDD edition the output belongs to, and is
    passed to CMORization unchanged. Separate runs covering different years of
    one case have to be given the same value, because the DRS keeps every time
    range of a variable in one version directory.
    """
    unknown = [stage for stage in stages if stage not in STAGES]
    if unknown:
        raise ValueError(f"Unknown stage(s) {unknown}; choose from {list(STAGES)}")
    for package in enforce_diag_packs or []:
        if package not in {"aerocom", "cosp"}:
            raise ValueError(
                f"Unknown diagnostic package {package!r}; "
                "choose from ['aerocom', 'cosp']"
            )
    if plot_years is not None:
        if not plots:
            raise ValueError("--plot-years limits the plots, so it needs --plots")
        year_range(plot_years)
    wanted_realms = list(realms) if realms else realms_for(model)
    # Needed whatever the realms, because it identifies the case rather than
    # only the grid the atmosphere realms regrid from: source_id,
    # nominal_resolution and every realm's grid label are keyed by it.
    if model_res is None:
        raise ValueError(
            "The resolution the case was run at must be given; it identifies "
            "the case, not only the grid the atmosphere realms regrid from"
        )
    if model_res not in MODEL_RESOLUTIONS:
        raise ValueError(
            f"Unknown atmosphere resolution {model_res!r}; "
            f"choose from {list(MODEL_RESOLUTIONS)}"
        )

    case_dir = Path(case_dir)
    outdir = Path(outdir)
    scripts_dir = Path(scripts_dir)
    timeseries_root = outdir / "timeseries"
    cmor_root = outdir / "cmor"

    plan = Plan(timeseries_root=timeseries_root, cmor_root=cmor_root)

    for realm in wanted_realms:
        if realm not in REALM_COMPONENT:
            raise ValueError(
                f"Realm {realm!r} has no component directory; "
                f"known realms: {sorted(REALM_COMPONENT)}"
            )
        inputdir = history_dir(case_dir, realm)
        if not inputdir.is_dir():
            plan.skipped.append(f"{realm}: no history directory at {inputdir}")
            continue

        fx_variables = selected_variables_for(model, realm, "fx", variables)
        run_fx = variables is None or bool(fx_variables)
        fx_without_streams = (
            "fx" in stages
            and run_fx
            and (
                variables is not None
                or (frequencies is not None and "fx" in frequencies)
            )
        )
        declared = _realm_frequencies(model, realm, frequencies)
        if not declared and not fx_without_streams:
            plan.skipped.append(
                f"{realm}: none of the requested frequencies are declared"
            )
            continue

        sheet_for_patterns = (
            ice_sheet or DEFAULT_ICE_SHEET if realm == "landIce" else None
        )
        realm_frequencies = written_frequencies(
            case_dir, model, realm, declared, sheet_for_patterns
        )
        absent = [f for f in declared if f not in realm_frequencies]
        if absent:
            plan.skipped.append(
                f"{realm}: no history files for {absent}; this case did not "
                "write those streams"
            )
        if not realm_frequencies and not fx_without_streams:
            continue
        if (
            needs_years(realm)
            and years is None
            and realm_frequencies
            and {"timeseries", "cmor"} & set(stages)
        ):
            raise ValueError(f"--years is required for {realm}. {YEARS_NEEDED}")

        sheet = ice_sheet or DEFAULT_ICE_SHEET if realm == "landIce" else None
        ts_dir = timeseries_root / realm
        variables_by_frequency = {
            frequency: selected_variables_for(model, realm, frequency, variables)
            for frequency in realm_frequencies
        }
        if variables is not None:
            variables_by_frequency = {
                frequency: selected
                for frequency, selected in variables_by_frequency.items()
                if selected
            }
            realm_frequencies = list(variables_by_frequency)
        if variables is not None and not variables_by_frequency and not run_fx:
            plan.skipped.append(
                f"{realm}: none of the requested variables are mapped at "
                "the requested frequencies"
            )
            continue
        ts_variables = None
        if variables is not None:
            ts_variables = list(
                dict.fromkeys(
                    variable
                    for selected in variables_by_frequency.values()
                    for variable in selected or ()
                )
            )

        if (
            "timeseries" in stages
            and realm_frequencies
            and (variables is None or bool(ts_variables))
        ):
            plan.steps.append(
                _timeseries_step(
                    scripts_dir=scripts_dir,
                    realm=realm,
                    inputdir=inputdir,
                    ts_dir=ts_dir,
                    model=model,
                    frequencies=realm_frequencies,
                    years=years,
                    workers=ts_workers,
                    sheet=sheet,
                    tables_root=tables_root,
                    overwrite=overwrite_timeseries,
                    variables=ts_variables,
                )
            )

        # Time-invariant variables, once per realm.  They are read from the
        # raw history files rather than the time series -- the generator gives
        # a field without a time axis no file of its own, and CLM writes some
        # only to the first history file -- and cmor_driver.py skips any
        # already in the output tree, so repeating this step is cheap.
        if "fx" in stages and run_fx:
            plan.steps.append(
                _cmor_step(
                    scripts_dir=scripts_dir,
                    realm=realm,
                    frequency="fx",
                    workers=cmor_workers,
                    ts_dir=inputdir,
                    cmor_root=cmor_root,
                    model=model,
                    model_res=model_res,
                    experiment=experiment,
                    sheet=sheet,
                    variant_label=variant_label,
                    tables_root=tables_root,
                    stage="fx",
                    data_version=data_version,
                    variables=fx_variables,
                )
            )
        if "fx" in stages and "validate" in stages and run_fx:
            plan.steps.append(
                _validate_step(
                    scripts_dir=scripts_dir,
                    realm=realm,
                    frequency="fx",
                    cmor_root=cmor_root,
                    model=model,
                    experiment=experiment,
                    variant_label=variant_label,
                    plots=False,
                    html=html,
                    max_plots=max_plots,
                    source_id=source_id_for_resolution(model, model_res),
                    variables=None if refresh_full_validation else fx_variables,
                    enforce_diag_packs=enforce_diag_packs,
                )
            )

        for frequency in realm_frequencies:
            if "cmor" in stages:
                plan.steps.append(
                    _cmor_step(
                        scripts_dir=scripts_dir,
                        realm=realm,
                        frequency=frequency,
                        workers=cmor_workers,
                        years=years,
                        ts_dir=ts_dir,
                        cmor_root=cmor_root,
                        model=model,
                        model_res=model_res,
                        experiment=experiment,
                        data_version=data_version,
                        sheet=sheet,
                        variant_label=variant_label,
                        tables_root=tables_root,
                        case_dir=case_dir,
                        variables=variables_by_frequency[frequency],
                    )
                )
            if "validate" in stages:
                plan.steps.append(
                    _validate_step(
                        scripts_dir=scripts_dir,
                        realm=realm,
                        frequency=frequency,
                        cmor_root=cmor_root,
                        model=model,
                        source_id=source_id_for_resolution(model, model_res),
                        experiment=experiment,
                        variant_label=variant_label,
                        plots=plots,
                        html=html,
                        max_plots=max_plots,
                        plot_years=plot_years,
                        plot_workers=plot_workers,
                        variables=(
                            None
                            if refresh_full_validation
                            else variables_by_frequency[frequency]
                        ),
                        enforce_diag_packs=enforce_diag_packs,
                    )
                )

    return plan


def _realm_frequencies(
    model: str, realm: str, requested: Sequence[str] | None
) -> list[str]:
    """Return the declared frequencies of a realm, narrowed to those requested."""
    declared = frequencies_for(model, realm)
    if not requested:
        return declared
    return [frequency for frequency in declared if frequency in requested]


def _timeseries_step(
    *,
    scripts_dir,
    realm,
    inputdir,
    ts_dir,
    model,
    frequencies,
    years,
    workers,
    sheet,
    tables_root=None,
    overwrite=False,
    variables=None,
) -> Step:
    """Return the gen_timeseries.py step for one realm."""
    command = [
        # PYTHON,
        # str(Path(scripts_dir) / "gen_timeseries.py"),
        str(Path(scripts_dir) / "gen_timeseries"),
        "--inputdir",
        str(inputdir),
        "--outputdir",
        str(ts_dir),
        "--realm",
        realm,
        "--model",
        model,
        "--workers",
        str(workers),
        "--frequency",
        *frequencies,
    ]
    if years:
        command += ["--years-spec", years]
    if sheet:
        command += ["--ice-sheet", sheet]
    if tables_root:
        command += ["--tables-root", str(tables_root)]
    if overwrite:
        command.append("--overwrite_timeseries")
    if variables:
        command += ["--cmip-vars", *variables]
    return Step(
        key=f"timeseries-{realm}",
        stage="timeseries",
        realm=realm,
        command=command,
        workers=workers,
    )


DATA_VERSION_RECORD = "data_versions.md"


def record_data_version(
    cmor_root: os.PathLike | str,
    data_version: str,
    note: str | None = None,
) -> bool:
    """Append one line for a data version to the record beside the output tree.

    The record says what each edition of the dataset was for, which the
    version directory cannot say on its own. It sits in the CMOR root, above
    the DRS tree, so nothing stray lands in what is published.

    A version already in the file is left alone and False is returned, so the
    chunks of one run add one line between them rather than one each.
    """
    path = Path(cmor_root) / DATA_VERSION_RECORD
    recorded = path.read_text(encoding="utf-8") if path.exists() else ""
    if any(
        line.split(" ", 1)[0] == data_version
        for line in recorded.splitlines()
        if line.strip()
    ):
        return False

    today = dt.date.today().isoformat()
    line = f"{data_version}  {today}"
    if note:
        line += f"  {note.strip()}"
    header = recorded.rstrip() if recorded.strip() else "# Data versions\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{header}\n{line}\n", encoding="utf-8")
    return True


def _cmor_step(
    *,
    scripts_dir,
    realm,
    frequency,
    workers,
    years=None,
    ts_dir,
    cmor_root,
    model,
    model_res,
    experiment,
    data_version,
    sheet,
    variant_label=None,
    tables_root=None,
    case_dir=None,
    variables=None,
    stage="cmor",
) -> Step:
    """Return the cmor_driver.py step for one realm and frequency.

    For frequency 'fx', ``ts_dir`` is the raw history directory and the step
    belongs to the 'fx' stage.
    """
    command = [
        # PYTHON,
        # str(Path(scripts_dir) / "cmor_driver.py"),
        str(Path(scripts_dir) / "cmor_driver"),
        "--realm",
        realm,
        "--frequency",
        frequency,
        "--tsdir",
        str(ts_dir),
        "--outdir",
        str(cmor_root),
        "--model",
        model,
        "--experiment",
        experiment,
        "--data-version",
        data_version,
        "--workers",
        str(workers),
    ]
    if model_res:
        command += ["--model-res", model_res]
    # The same spec the time series step was given, so the output files cover
    # the same spans as the time series that produced them.
    if years:
        command += ["--years", str(years)]
    if sheet:
        command += ["--ice-sheet", sheet]
    if variant_label:
        command += ["--variant-label", variant_label]
    if tables_root:
        command += ["--tables-root", str(tables_root)]
    # The driver reads the run's parent from env_run.xml, so the case is
    # named only when the archive holds that file.
    if case_dir and env_run_path(case_dir).is_file():
        command += ["--case-dir", str(case_dir)]
    if variables:
        command += ["--cmip-vars", *variables]
    return Step(
        key=f"cmor-{realm}-{frequency}",
        stage=stage,
        realm=realm,
        frequency=frequency,
        command=command,
        workers=workers,
    )


def _validate_step(
    *,
    scripts_dir,
    realm,
    frequency,
    cmor_root,
    model,
    source_id,
    experiment,
    variant_label=None,
    plots=False,
    html=False,
    max_plots=None,
    plot_years=None,
    plot_workers=1,
    variables=None,
    enforce_diag_packs=None,
) -> Step:
    """Return the validate_cmor_output.py step for one realm and frequency."""
    command = [
        # PYTHON,
        # str(Path(scripts_dir) / "validate_cmor_output.py"),
        str(Path(scripts_dir) / "validate_cmor_output"),
        "--model",
        model,
        "--source-id",
        source_id,
        "--realm",
        realm,
        "--frequency",
        frequency,
        "--experiment",
        experiment,
        "--root-output-path",
        str(cmor_root),
        "--strict",
    ]
    if enforce_diag_packs:
        command += ["--enforce-diag-pack", *enforce_diag_packs]
    if variant_label:
        command += ["--ensemble-member", variant_label]
    if plots:
        # Both kinds: a time series per variable says whether the values are
        # plausible over time, a map says whether they are in the right place.
        command += ["--plot-timeseries", "--plot-maps"]
        command += ["--plot-workers", str(plot_workers)]
        if plot_years is not None:
            command += ["--plot-years", plot_years]
    if max_plots is not None:
        command += ["--max-plots", str(max_plots)]
    if html:
        command.append("--html")
    if variables:
        command += ["--variables", *variables]
    return Step(
        key=f"validate-{realm}-{frequency}",
        stage="validate",
        realm=realm,
        frequency=frequency,
        command=command,
        # Only plotting spreads over processes; the checks run in one.
        workers=plot_workers if plots else None,
    )
