# Installation howto
We assume that the user wants to use micromamba per default for now.

## Why micromamba?
micromamba is a fast, lightweight, statically linked C++ package manager and virtual environment tool built from the same codebase as mamba for installing conda packages. Unlike standard Conda or Mamba distributions, it comes as a single self-contained binary with no base environment or pre-installed Python. There's also no pre-installed conda channel.

## Why no pure pip install?
Unfortunately neither cmor nor esmpy can be installed via PyPI. `esmpy` is hard to compile from source and therefore mamba brings a major advantage.
`cmor` only provides pip installable wheels on their github web page, but unfortunately didn't put them on PyPI.

## Why a mixture between `pip install` and `mamba`?
The principle to take everything that has to be installed from `conda` / `mamba` from there and everything that can be installed from `pip` via `pip` has proven to be the most stable way of python installations. 
But it's important to remember that one has to re-install the environment from scratch in case of major updates or unexplainable problems. If only packages installed via pip are being updated, that is usually fine.

## Installation
### download micromamba
```
"${SHELL}" <(curl -L https://micro.mamba.pm/install.sh)
```
Log out and in again
### set default conda / mamba channel
```
micromamba config append channels conda-forge
micromamba config set channel_priority strict
```

### create environment
```
micromamba create -n cmi7-prep.3.12 python=3.12
```
### activate environment
```
micromamba activate cmi7-prep.3.12
```
### install esmpy
```
micromamba install esmpy 
```


### download fitting cmor (link is for cmor 3.16 and Python 3.12 above)
```
wget https://github.com/PCMDI/cmor/releases/download/3.16.0/cmor-3.16.0-cp312-cp312-manylinux_2_28_x86_64.whl
pip install ./cmor-3.16.0-cp312-cp312-manylinux_2_28_x86_64.whl
```
### clone repository
```
git clone git@github.com:jgriesfeller/cmip7-prep.git
```

### pip install whole thing
```
cd cmip7-prep
pip install .
```

## usage
All scripts are callable as a stand alone command line interface. The user or the scripts don't have to know where the python interpreter is located. The command line commands can be started from everywhere.
No tweaking of python paths in the application code necessary.

Example:

### run_reference_case
```
jang@ideacentre:~/cmip7-prep$ run_reference_case -h
usage: run_reference_case [-h] --case-dir CASE_DIR --outdir OUTDIR --model {noresm,cesm} --model-res
                          {ne30,NorESM3-LM,NorESM3-MM,custom} --experiment EXPERIMENT --data-version vYYYYMMDD
                          [--realms REALM [REALM ...]] [--frequencies FREQ [FREQ ...]]
                          [--variables VARIABLE [VARIABLE ...]] [--missing-only] [--years YEARS]
                          [--stages {timeseries,fx,cmor,validate} [{timeseries,fx,cmor,validate} ...]]
                          [--variant-label rXiYpZfW] [--ice-sheet {gris,ais}] [--data-version-note TEXT] [--plots]
                          [--html] [--max-plots N] [--ts-workers TS_WORKERS] [--cmor-workers CMOR_WORKERS]
                          [--force] [--dry-run] [--stop-on-failure] [--tables-root TABLES_ROOT]
                          [--log-level LOG_LEVEL]

Run time series generation, CMORization and validation over one archived case, for every realm, and report the
result.

options:
  -h, --help            show this help message and exit

required arguments:
  --case-dir CASE_DIR   Archived case root, holding atm/, lnd/, ice/, glc/ and ocn/
  --outdir OUTDIR       Directory to write timeseries/ and cmor/ output into
  --model {noresm,cesm}
                        Model whose include patterns and variable mappings to use. The wrong one produces
                        plausible but wrong output.
  --model-res {ne30,NorESM3-LM,NorESM3-MM,custom}
                        Model resolution, as named in data/<model>_grids.yaml. It selects the grid each realm's
                        input is on and the grid label its output carries, so every realm needs it.
  --experiment EXPERIMENT
                        CMIP7 experiment_id of the case, e.g. piControl. Checked against the controlled vocabulary
                        before any work starts.
  --data-version vYYYYMMDD
                        Edition of the dataset this output belongs to, as the date vYYYYMMDD. It is the <version>
                        directory the DRS path ends in. Separate runs covering different years of one case need
                        the same value, because the DRS keeps every time range of a variable in one version
                        directory.

selecting what to run:
  --realms REALM [REALM ...]
                        Realms to process (default: every realm the model declares)
  --frequencies FREQ [FREQ ...]
                        Frequencies to process (default: every frequency each realm declares)
  --variables VARIABLE [VARIABLE ...]
                        Only generate, CMORize and validate these branded CMIP7 variable names. The selection is
                        applied per realm and frequency.
  --missing-only        Read missing_variables.csv from prior validation reports in the output tree with the same
                        ensemble scope and rerun only those branded variables; when validation is selected,
                        refresh the full reports for affected scopes
  --years YEARS         Years to process, as gen_timeseries.py's --years-spec: first:last:increment, e.g.
                        1526:1527:2 for two years in one file
  --stages {timeseries,fx,cmor,validate} [{timeseries,fx,cmor,validate} ...]
                        Stages to run (default: all four)
  --variant-label rXiYpZfW
                        Ensemble member to label the output with, e.g. r1i1p1f1 (cmor_driver.py's --realization-
                        initialization-physics-forcing). Needed when producing output for submission rather than
                        just exercising the chain, since it distinguishes members.
  --ice-sheet {gris,ais}
                        Ice sheet for the landIce realm (default: gris)
  --data-version-note TEXT
                        What this data version is for, e.g. 'starting the cmorization'. Recorded with the version
                        and the date in data_versions.md in the CMOR root, which is what says why one edition
                        replaced another. A version already recorded there keeps its note.

what to report:
  --plots               Have validation plot each variable: a mean time series, and a time-mean map where the data
                        are on a plottable grid
  --html                Have validation rebuild its static HTML index, so the reports and plots for every realm
                        can be browsed in one place. The index also shows this run: each step's result, time and
                        workers, and the command it was started with
  --max-plots N         Plot at most N variables per plot type (default: no limit)

how to run:
  --ts-workers TS_WORKERS
                        Worker processes for time series generation (default: 4, chosen to be polite on a shared
                        interactive node). See --cmor-workers for the other stage.
  --cmor-workers CMOR_WORKERS
                        Worker processes for CMORization (default: 4). Counted separately from --ts-workers
                        because a CMOR worker holds one variable's regridded arrays for the window being written,
                        around 350 MB for a ten-year window. Cores rather than memory usually limit how many are
                        useful.
  --force               Run every step again, including those a previous run in this output directory already
                        completed, and rewrite time series that already exist
  --dry-run             Print the commands that would run, and exit
  --stop-on-failure     Stop after a failing time series or CMORization step instead of keeping on going.
                        Validation failures never stop a run whether this is given or not: validation reports
                        rather than produces, and under --strict it fails while any requested variable is missing.
  --tables-root TABLES_ROOT
                        cmip7-cmor-tables checkout. Used to check --experiment against the controlled vocabulary
                        before starting, and passed on to CMORization (default: the one beside this repo)
  --log-level LOG_LEVEL
                        Default: INFO

```
