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

## Plot a few years of a long run

```bash
--stages validate --plots --plot-years 296:300 --html --force
```

A plot reads every year it covers, so plotting all of a long run is slow.
`--plot-years` limits the plots to the years named, and only those years are
read. The time series shows those years alone, so it does not show drift over
the run.

The plots are drawn by 4 worker processes, one variable each at a time.
`--plot-workers` changes that number.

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

To regenerate NorESM sea-ice velocity output from existing time series, add
these options to the original run command:

```bash
--realms seaIce --stages cmor validate \
--variables siu_tavg-u-hxy-si siv_tavg-u-hxy-si
```

Use the affected frequencies and branded variable names. A targeted run
doesn't need `--force`; for a whole sea-ice realm rerun, use
`--realms seaIce --stages cmor validate --force`. Native `ULAT`/`ULON` fields
now write under `g206`. Old `g202` copies are not removed automatically:
validate the replacement before retiring the old copies.

For Greenland CISM, use `--realms landIce --ice-sheet gris --frequencies yr`
and select the affected variables with `--variables`, for example
`xvelsurf_tavg-u-hxy-is` and `yvelsurf_tavg-u-hxy-is`. With
`--stages cmor validate`, existing time series are reused. Native velocity
fields now write under `g193`; mass-point fields stay on `g194`. Validate the
replacement before retiring any old velocity files under `g194`.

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
Reports must have the same ensemble scope as the run: the same
`--variant-label`, or no ensemble filter on either. Each realm/frequency
directory holds only the latest full report, so validate the desired member
again before using `--missing-only` if another member's report replaced it or
the report's ensemble scope is unavailable.
Use `--frequencies fx` to repair only fixed fields. These read the realm's raw
history directory directly, without generating time series; the necessary
history files must still be present.

## Enforce NorESM diagnostic packages

Whether NorESM AeroCom and COSP diagnostic packages have been enabled for an experiment is inferred independently by default.
Validation matches the full package field lists against the resolved
`timeseries/<realm>/` GenTS filenames. With no matching field, or no resolvable
timeseries directory, inferred as COSP or AeroCom not being enabled.

Force one or both packages to be validated as they were enabled:

```bash
--enforce-diag-pack aerocom cosp
```

Enforcement takes precedence over inference. The option can be used with
`run_reference_case.py` or directly with `validate_cmor_output.py`.

An inferred-off package's missing variables are reported as informational
`requires_aerocom` or `requires_cosp` entries. They do not fail `--strict` and
are excluded from `missing_variables.csv` and `--missing-only`. An enforced
package is ordinary missing-variable behavior: missing output fails
`--strict`, and its variables are eligible for `--missing-only`.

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

## A run made in several cases

A run may be made in several cases, each started from the end of the one
before. The parent of such a run is the parent of its first case, and the
branch attributes of every case's output come from that first case.

For `noresm` the first case is found from `--case-dir`. A case carries on the
case it started from when it starts on the date it was started from and the two
case names agree up to their first full stop. So
`nHistGHGGaxg.LM.nor30b29a.r1i1p1f1.026.20261118` carries on
`nHistGHGGaxg.LM.nor30b28.r1i1p1f1.010.20261030`. Each earlier case has to be
archived beside the one that started from it.

When that rule does not find the right case, name it to `cmor_driver.py`:

```bash
--first-case-dir <the archived case directory of the first case>
```

For `cesm` the first case is `--case-dir` unless `--first-case-dir` names
another.

## Correct the branch attributes of output already written

`branch_time_in_parent`, `branch_time_in_child` and `parent_time_units` are in
each file's header, so they can be corrected without CMORizing again. This
reports the files whose attributes differ from what `cmor_driver.py` would
write, and changes nothing:

```bash
python scripts/fix_branch_attributes.py --model noresm \
  --case-dir <the archived case directory> --outdir <outdir>
```

Add `--apply` to rewrite the three attributes in those files. The data is not
touched. Run it as a user who may write to the files, and before the files are
published.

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
