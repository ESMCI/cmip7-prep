# What a run produces

## The output directory

Everything a run writes goes under `--outdir`, in four places:

```text
<outdir>/
  timeseries/
  cmor/
  logs/
  completed_steps_<period>.json
```

The `<period>` in a name comes from `--years`, so `1:50:10` gives `1-50`. The
output tree and the time series are shared between periods, because the
periods are one dataset.

### The time series

| path | holds |
|---|---|
| `timeseries/<realm>/` | one file per model variable, each covering the whole period |

These are written by the time series stage from the case's history files, and
they are what the CMORization stage reads. They are not CMIP7 output, so they
carry the model's own variable names.

### The CMOR output

| path | holds |
|---|---|
| `cmor/MIP-DRS7/CMIP7/...` | the CMORized files, in the CMIP7 directory structure |
| `cmor/logs/<realm>/` | one CMOR log per variable, region and frequency |
| `cmor/data_versions.md` | one line per data version, with the date and what it was for |

A CMOR log is named for what it covers, such as
`cmor_ta_tavg-p19-hxy-air_glb_mon_1-10.log`. The directory structure under
`MIP-DRS7/` is described under
[The CMOR output structure](#the-cmor-output-structure) below.

`data_versions.md` sits beside that tree rather than inside it, so it is not
part of what gets published. A run adds a line the first time it sees a
version, giving the version, the date and whatever `--data-version-note` said.

### The validation reports

These live under `cmor/validation_reports/`. Each realm and frequency gets its
own directory, named `<model>_<source-id>_<realm>_<experiment>_<frequency>`,
and one index covers them all.
Ensemble members share this directory: validating another member replaces the
previous full report. `--missing-only` requires its ensemble scope to match the
requested `--variant-label` (or both to be unfiltered).

Validation restricted with `--variables` writes instead under
`validation_reports/targeted/`, with its own optional HTML index. It does not
change the full reports used by `--missing-only`. An explicit validator
`--report-dir` overrides these default locations.

| file | holds |
|---|---|
| `index.html` | the browsable index, covering every realm and frequency validated so far |
| `run_report_<years>.json` | each step of a run over those years: its result, time, workers and command |
| `validation_summary.md` | the counts, and the variables behind each count |
| `validation_summary.json` | the same content, for a machine to read |
| `missing_variables.csv` | ordinary missing variables; NorESM variables requiring an inferred-off diagnostic package are excluded |
| `requires_diag_pack.csv` | NorESM variables requiring AeroCom or COSP package |
| `log_records.csv` | one row per CMOR log, with its error lines |
| `dimension_inventory.csv` | the dimensions and sizes each produced variable came out with |
| `redundant_files.csv` | files whose period another file already covers |
| `plots/` | the time series, map and zonal plots, when plotting was asked for |

`index.html` and the run reports sit at the top of `validation_reports/` and
the rest sit inside each subset directory.

For NorESM, validation infers AeroCom and COSP independently from matching
GenTS time-series filenames. `validation_summary.json` records both packages
under `diag_packs`, with `status`, `mode`, detected fields and evidence source.
If neither a matching field nor `--enforce-diag-pack aerocom` or
`--enforce-diag-pack cosp` marks a package on, missing variables that depend
only on that package are informational `requires_aerocom` or `requires_cosp`
entries. They do not fail `--strict` and are not written to
`missing_variables.csv`, so `--missing-only` does not retry them. An enforced
package is treated as on regardless of time-series evidence, and its missing
outputs follow ordinary missing-variable behavior.

An absent or unresolved timeseries directory is interpreted as no inferred
package evidence, so its package-dependent variables are off when inference is
used. This inference and enforcement has no effect for CESM.

### The run logs

| path | holds |
|---|---|
| `logs/run.log` | the driver's own account of the whole run |
| `logs/<period>/<step>.log` | one step's output, such as `1-50/cmor-atmos-day.log` |
| `completed_steps_<period>.json` | which steps finished, so that a repeated run resumes rather than starting over |

Each period keeps its own step logs and its own record of what finished, so
running years 51-100 cannot overwrite what years 1-50 left behind.

## Where the logs go

A run writes logs in four places, from the shortest account to the longest.

**The file you redirect to.** `~/reference_run.log` in the tutorial, or
whatever you named. It holds everything the run printed to the terminal, and is
the one to tail while a run is going.

**`<outdir>/logs/run.log`.** The driver's own account of itself: the command
each step ran, one line per step saying how it ended and how long it took, and
the summary table. It is appended to rather than replaced, so one file tells
the story of every run into that output directory. Each run starts with a
`RUN STARTED` banner.

**`<outdir>/logs/<period>/<step>.log`.** One step's whole output, both standard
output and standard error. As an example, `logs/1-50/cmor-atmos-day.log` is the
CMORization of the atmosphere at daily frequency over years 1 to 50, and
`logs/1-50/timeseries-seaIce.log` is sea-ice time series generation. These are
kept per period, so a run over years 51-100 cannot overwrite the account of
years 1-50. The summary table names the file for each step that failed.

**`<outdir>/cmor/logs/<realm>/`.** CMOR's own logs, one per variable, region,
frequency and window of years. As an example,
`cmor/logs/atmos/cmor_ta_tavg-p19-hxy-air_glb_mon_1-10.log` is what CMOR
reported while writing that variable over years 1 to 10. A units or dimension
error appears here and nowhere else, and validation reads these files to report
which variables have errors.

`<outdir>/completed_steps_<period>.json` is not a log but belongs with them. It
records which steps finished, and a rerun reads it to decide what to skip.

## The CMOR output structure

CMIP7 prescribes the directory structure, and there is no realm level in it:

```text
MIP-DRS7/CMIP7/CMIP/NCC/NorESM3-LM/piControl/r1i1p1f1/glb/mon/tas/tavg-h2m-hxy-u/g202/v20260401/
    tas_tavg-h2m-hxy-u_mon_glb_g202_NorESM3-LM_piControl_r1i1p1f1_000101-001012.nc
```

Every realm writes into the same tree, and a file's path records its variable
but not which realm produced it. The region level is `glb` for most variables,
and `nh` or `sh` for the hemispheric sea-ice aggregates.

The last level is the data version, given by `--data-version`. Every time range
of a variable belongs in one version directory, so a run split into year chunks
gives all of them the same value.

Each filename ends with the period it covers, so `--years 1:50:10` gives five
files per variable whose periods join up with no gap or overlap.

### Global metadata

The shared CMIP7 dataset builder uses `variant_label` for the ensemble member
and `grid_label` for the output grid. It does not emit the legacy attributes
`member_id`, `grid`, `branch_method`, `source_type`, `sub_experiment_id` or
`sub_experiment`. Fixed-field writing also leaves `grid` unset. Parent-experiment
attributes and branch times are unchanged by this metadata update.

NorESM output from every realm includes:

```text
contact = "Please send any requests or bug reports to noresm-ncc@met.no."
EMD = "https://emd.wcrp-cmip.org/docs/Model/?model=noresm3-lm"
```

The `EMD` URL above is for NorESM3-LM; NorESM3-MM uses `model=noresm3-mm`.
These optional attributes come from `contact` and the resolution-keyed
`emd_urls` in the `dataset` block of
[`noresm_grids.yaml`](../data/noresm_grids.yaml). An unlisted resolution has no
`EMD` attribute, rather than pointing to a different model configuration.
CESM does not inherit NorESM's contact or documentation URL.

This policy applies to newly generated output using the shared builder.
Existing files are not modified, and callers supplying their own dataset JSON
remain responsible for its attributes.

## The end-of-run table

When a run finishes it prints a table of what it did. The table is written to
two files:

- `<outdir>/logs/run.log`, which holds the driver's own lines and nothing else.
- The file you redirected to, which also holds everything the three scripts
  printed.

`run.log` is written as the run goes, so the table is there even if the
connection drops.

```text
==============================================================================
REFERENCE CASE RUN
==============================================================================
  timeseries-seaIce        412.3s  warning
  cmor-seaIce-mon         1831.7s  ok
  validate-seaIce-mon       96.4s  reported problems
  timeseries-land           55.2s  FAILED (1)
------------------------------------------------------------------------------
  1 ok, 1 reported problems, 1 with warnings, 1 failed, 2395.6s
  by stage: cmor 1831.7s, timeseries 467.5s, validate 96.4s

  logs for the failures:
    timeseries-land: logs/1-50/timeseries-land.log
```

The four labels mean different things, and only one of them needs chasing:

`ok`
: The step did what it was asked. `ok, nothing to write` is a CMOR step for a
  realm and frequency with no requested variable that is mapped. That is all
  there was to do, and a resume skips the step.

`warning`
: A time series step found no output for a frequency the realm declares,
  because the case wrote no history files at that frequency or none holding
  the variables the realm needs. Rerunning cannot change that, so the run
  carries on and a resume skips the step. The bottom of its log says which
  frequency.

`reported problems`
: Validation ran and found something to report. That is its job: under
  `--strict` it reports whenever a requested variable is missing. Read the
  report rather than rerunning the step.

`FAILED (n)`
: Something went wrong. This is the only label worth chasing, and the table
  lists the log for each one. With `--stop-on-failure` the run stops at the first
  failure, because everything after it would read input that is not there.

The run's own exit code is 1 only if something failed; warnings and validation
reports leave it at 0.

## Reading a validation report

Start with the plain-text summary:

```bash
cat <outdir>/cmor/validation_reports/noresm_seaIce_piControl_mon/validation_summary.md
```

It distinguishes **mapped** variables (all requested variables mapped in this
realm) from **expected** variables (mapped variables excluding unwritten output
requiring an inferred-off AeroCom/COSP package). Expected equals produced plus
ordinary missing. Log errors are reported separately and may overlap either
category; they are not added to that total. The HTML overview shows both mapped
and expected counts.

The JSON `counts.expected_variables` uses this adjusted count. The top-level
`expected_variables` list retains the full mapped selection for compatibility
and to keep optional-package variables visible in the reports.
`missing_variables.csv` contains the ordinary missing variables, one per line,
which is usually the number worth attention.

For the browsable version, open
`<outdir>/cmor/validation_reports/index.html` in a browser. It needs no web
server, covers every realm and frequency validated so far, and has filters for
experiment, frequency, realm, status and variable.

Its Run tab shows the run itself, for a reader who cannot open the logs. It
gives the time and worker hours of each stage, a count of the problems
validation reported, and every step with its result, workers and time. A failed
step also shows the last lines of its log. The command the run was started with
is shown once, at the end. The tab is drawn from
`run_report_<years>.json`, which `run_reference_case.py` writes after every
step whether or not `--html` is given.

A run made before `run_reference_case.py` wrote run reports has none. Its
`logs/run.log` holds the same facts except the command the run was started
with. This builds the run reports from that file and rebuilds `index.html`:

```bash
python scripts/run_report_from_log.py --outdir <outdir>
```
