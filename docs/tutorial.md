# Tutorial

This runs the whole chain over one case. The example is a fifty-year NorESM
piControl case on NIRD.

## Look before you run

`--dry-run` prints every step it would run, with the exact command, and exits.
A full run is hours long, so check the plan first.

```bash
cd ~/cmip7-prep/scripts
python run_reference_case.py \
  --case-dir <the archived case directory> \
  --outdir <where the output should go> \
  --model noresm --model-res NorESM3-LM \
  --years 1:50:10 \
  --experiment piControl --variant-label r1i1p1f1 \
  --data-version v20260401 \
  --plots --html \
  --dry-run
```

## Run it

The same command without `--dry-run`. A dropped connection kills the run, so
start it under `nohup` or in a `tmux` session.

```bash
cd ~/cmip7-prep/scripts
nohup python run_reference_case.py \
  --case-dir <the archived case directory> \
  --outdir <where the output should go> \
  --model noresm --model-res NorESM3-LM \
  --years 1:50:10 \
  --experiment piControl --variant-label r1i1p1f1 \
  --data-version v20260401 --data-version-note "starting the cmorization" \
  --plots --html \
  > ~/reference_run.log 2>&1 &
```

```bash
tail -f ~/reference_run.log
```

## The arguments

`--case-dir`
: The archived case root, holding `atm/`, `lnd/`, `ice/`, `glc/` and `ocn/`.

`--outdir`
: Where `timeseries/` and `cmor/` are written. Put it beside the case it came
  from, as `<case>.cmor`, so the output lives with the case rather than on
  scratch. Each validation report records the path it scanned, so choose the
  final location before the run rather than moving the tree afterwards.

`--model`
: `noresm` or `cesm`. This selects the variable mappings and the history file
  patterns. The wrong one produces plausible but wrong output.

`--model-res`
: The resolution as named in `data/<model>_grids.yaml`: `NorESM3-LM`,
  `NorESM3-MM`, `ne30` or `custom`. It decides the grid each realm's input is
  on and the grid label its output carries. A case with `.LM.` in its name is
  `NorESM3-LM`.

`--experiment`
: The CMIP7 `experiment_id`, such as `piControl`. It is checked against the
  controlled vocabulary before any work starts, so a typo fails in seconds
  rather than hours.

`--data-version vYYYYMMDD`
: The edition of the dataset this output belongs to, as a date. It is the last
  directory of every output path, after the grid label. There is no default,
  because one taken from the clock would put a run split over several days into
  several version directories, and the DRS keeps every time range of a variable
  in one of them. Separate runs covering different years of one case have to be
  given the same value.

`--data-version-note`
: What this version is for, such as `"starting the cmorization"` or `"fixing a
  problem in the cice history files"`. It is recorded with the version and the
  date in `cmor/data_versions.md`, which is what says why one edition replaced
  another. A version already recorded there keeps the note it has, so the
  chunks of one run add one line between them.

`--years FIRST:LAST:INCREMENT`
: The years to process, and how many go in each output file. `1:50:10` gives
  five ten-year files per variable rather than one fifty-year file. Which times
  belong to a window is decided by the data's own time axis, so renamed or
  differently split time series make no difference. Leaving it out puts
  everything in one file. Land ice requires it: CISM stamps a year's record at
  the end of that year, and the years tell the record written at the start of a
  run from a year of output.

`--variant-label`
: The ensemble member, such as `r1i1p1f1`. Needed for output you intend to
  submit, since it is what distinguishes one member from another.

`--plots`
: Have validation plot each variable: a mean time series, and a time-mean map
  where the data are on a plottable grid. This is most of validation's running
  time.

`--plot-years`
: With `--plots`, plot only a range of years, such as `296:300`. A plot reads
  every year it covers, so a short range keeps plotting a long run affordable.
  The time series then shows those years alone, and the maps are means over
  them. Each plot title and the index say which years were plotted. Validation
  itself still covers every year.

`--plot-workers`
: The number of processes that draw the plots, 4 by default. Each draws the
  plots of one variable at a time. The validation log gives the peak memory of
  the largest one, which says how many fit on the node.

`--html`
: Have validation rebuild the browsable index covering every realm validated so
  far. The index also shows the run: each step's result, time and workers, and
  the command it was started with.

## Doing less than everything

```bash
--realms seaIce --frequencies mon day     # one realm, two frequencies
--stages validate                         # one stage
--max-plots 20                            # cap the plotting
--plot-years 296:300                      # plot five years of a long run
--plot-workers 8                          # draw eight variables at a time
```

`--ts-workers`, `--cmor-workers` and `--plot-workers` all default to 4. Raising
`--cmor-workers` is usually limited by memory rather than cores: a worker holds
one variable's regridded arrays.
