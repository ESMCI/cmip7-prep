# Recipes

## Rerun after an interruption

Repeat the same command. Steps recorded as finished are skipped, so a run that
died in the middle continues rather than starting over.

What counts as finished:

- A time series or CMOR step counts if it succeeded, or if its only complaint
  was a frequency with no output.
- Validation counts unless it crashed, because reporting problems is its job.

## Run everything again anyway

```bash
--force
```

This skips nothing and rewrites time series that already exist. It is the right
flag after changing a variable mapping, and the wrong one if you only want
validation redone, because it will regenerate hours of time series.

## Redo only validation

```bash
--stages validate --force
```

`--force` is needed because the previous validation steps are recorded as
finished. With `--stages validate` it touches nothing else.

:::{warning}
Keep `--plots` on a validation rerun. Without it the plot references are
written out of `validation_summary.json`, and the HTML index then shows no
figures for that realm.
:::

## One realm, one frequency

```bash
--realms seaIce --frequencies day
```

## Test or repair selected variables

Pass branded CMIP7 names to narrow all three data-producing stages. The runner
maps them to the native fields needed by time-series generation, CMORization,
and strict validation:

```bash
--realms land aerosol \
--frequencies mon day \
--variables \
  cSoilPools_tavg-u-hxy-lnd \
  mmrbc_tavg-h2m-hxy-u
```

Existing time series are reused. Add `--stages cmor validate` when the existing
time-series output is already known to contain the required source fields.
Targeted selections always run their steps again and do not mark a whole
realm/frequency step complete in `completed_steps.json`.
Their validation reports go under `cmor/validation_reports/targeted/`, separate
from the full reports; a later targeted validation for the same scope replaces
the previous targeted report.

## Rerun the variables a validation report found missing

```bash
--missing-only
```

The runner reads `missing_variables.csv` under the existing
`cmor/validation_reports/` subsets, then applies the same branded-variable
filter to generation. Each variable keeps the frequency of the report it came
from, so a monthly miss is not regenerated for daily output. Validation
refreshes the full report for each affected realm and frequency, including
variables outside the repair selection. Combine it with `--realms`,
`--frequencies`, or `--stages` when only part of the reports should be
repaired; if `validate` is omitted from `--stages`, reports are not refreshed.

## Check the output files join up

Each variable's files should cover its period exactly once. This opens them and
checks the time axes, so it catches a gap or an overlap that filenames alone
would not show:

```bash
python check_window_joins.py <outdir>/cmor
```

It reports one line per variable and exits non-zero if any are wrong. Worth
running after any interrupted run, not only before submission.

## Run one stage by hand

The driver assembles these for you, but each runs on its own.

Time series for one realm:

```bash
python gen_timeseries.py \
  --inputdir <case>/atm/hist \
  --outputdir <outdir>/timeseries/atmos \
  --realm atmos --model noresm \
  --frequency mon day \
  --years-spec 1:50:10 \
  --workers 8
```

CMORize one realm and frequency:

```bash
python cmor_driver.py \
  --realm atmos --frequency mon \
  --model noresm --model-res NorESM3-LM --experiment piControl \
  --data-version v20260401 \
  --tsdir <outdir>/timeseries/atmos \
  --outdir <outdir>/cmor \
  --years 1:50:10 \
  --variant-label r1i1p1f1 \
  --workers 4
```

Validate one realm and frequency:

```bash
python validate_cmor_output.py \
  --model noresm --source-id NorESM3-LM \
  --realm seaIce --experiment piControl --frequency mon \
  --root-output-path <outdir>/cmor \
  --strict --plot-timeseries --plot-maps --html
```

## Publish the validation reports

The `validation_reports/` directory is self-contained, so it can be copied
whole to a web-served location:

```bash
rsync -av --delete <outdir>/cmor/validation_reports \
  /nird/datalake/NS9560K/www/diagnostics/noresm/$USER/<case>/
```

`--delete` makes the published copy match the fresh one exactly, so reports for
a realm you have since removed do not linger. Sync from the output directory
rather than from an earlier copy, or you republish stale reports.

## Limit the memory a run uses

```bash
--cmor-workers 2        # a CMOR worker holds one variable's regridded arrays
--ts-workers 4
```

`gen_timeseries.py` also takes `--memory-budget-gb` (default 16), divided
between its workers. On a shared node, fewer workers is the polite setting as
well as the safer one.
