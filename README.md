# Spatial-manifolds

Refactored from [Harry's repo, commit 40e65c2](https://github.com/HDClark94/spatial-manifolds). Core, reusable methods are in `src/`. `scripts/` applies those methods to our data. `paper/figure_code/` uses the results to rebuild the figures.

# **TODO: Check the reconstructed gamma-event LMMs and validate their results against the manuscript.**

## Setup

From the repository root:

```bash
uv sync --locked --extra analysis --extra manuscript --extra dev --extra anatomy
brainglobe install -a allen_mouse_10um # downloads atlas to reproduce anatomy figures
source .venv/bin/activate
cp configs/paths.example.toml configs/paths.local.toml
```

Edit `configs/paths.local.toml` based on paths on local machine. There is no need to modify `paths.example.toml`. The inputs to this workflow are nwb/sorted spikes after proprocessing, 1 kHz LFP/theta, per-session tuning-score tables and extracted eye landmarks. Their upstream generation is outside this repository.

## Reproduce the paper on one go
To reproduce the whole paper starting from the inputs on one go, from the repository root:

```bash
# delete previous results, stats, logs, caches, temp files, etc. first
rm -rf -- \
  results/analysis \
  results/stats \
  results/logs \
  results/.work \
  results/.cache \
  results/.matplotlib \
  results/.numba \
  paper/figures \
  paper/manuscript/build

python scripts/reproduce_paper.py
```

**However, it is very highly recommended to read through the step-by-step guidance below before running this command!**

## Step-by-step guidance

### 1. Run an analysis

**Only [Analysis pipeline to reproduce the paper](analysis_workflow_readme.md)** is required to reproduce all main figures, supplementary figures, tables, and statistics in the manuscript.

**[Additional analyses not used by the paper](additional_analyses.md)** contains some additional analyses that have been removed from the manuscript.

The two README guides give full commands in dependency order. Additional analyses that reuse paper classifications or labels link to those shared prerequisites.

All the analyses to reproduce the paper can be run locally. `run_analysis.py` runs **one explicit workload** specified by `--analysis`. To reproduce the whole paper, follow the full command sequence in [Analysis pipeline to reproduce the paper](analysis_workflow_readme.md).

To have a quick look at the available commands we can run:

```bash
python scripts/run_analysis.py --list
```

To quickly check if we have all the required data/files for certain analysis:

```bash
python scripts/run_analysis.py --analysis probe_contacts --check
```

To run the analysis:

```bash
python scripts/run_analysis.py --analysis probe_contacts
```

A few analyses support dividing the job into multiple parallel tasks based on worker number. `--workers N` launches all N workers concurrently and waits for them to finish.

```bash
python scripts/run_analysis.py --analysis classify_cell_types --workers 8 && \
  python scripts/run_analysis.py --analysis merge_cell_types # merge workers' results
```

Add the optional `--worker K` to run only worker K, numbered from 0 to N−1:

```bash
python scripts/run_analysis.py --analysis classify_cell_types --worker 0 --workers 8
```

The stats of some analyses require running a separate command. Again, for detailed command instructions, follow [Analysis pipeline to reproduce the paper](analysis_workflow_readme.md) and [Additional analyses not used by the paper](additional_analyses.md).

### 2. Making figures

The prerequisite of these commands is all required analysis results have been produced from commands above.

To selectively generate one figure,

```bash
python scripts/generate_figures.py --figure fig06 --full
python scripts/generate_figures.py --figure fig06 --panel
python scripts/generate_figures.py --figure fig06 --both
```

`--full` only generates one big figure combining all the panels. `--panel` only generates individual panels and stores them separately. `--both` generates and stores both final figure and individual panels.

To generate supplementary figures,

```bash
python scripts/generate_figures.py --figure figs06 --both
```

To generate all figures in the manuscript,

```bash
python scripts/generate_figures.py --figure paper --both
```

To generate all addtional figures (not required to reproduce the manuscript),

```bash
python scripts/generate_figures.py --figure extra --both
```

### 3. Building manuscript

Finally, to build the whole manuscript,

```bash
python scripts/build_manuscript.py --format cell
```

`--format cell` and `--format nature` create PDFs with Cell-type or Nature-style formatting, `--format docx` produces Word.

Figures are saved in `paper/figures/{main,supplementary,extra}/`. Panels are saved in `paper/figures/panels/`. Final manuscripts are saved in `paper/manuscript/build/`.

## Better reproduce the paper on one go

`--workers` and `--format` are accepted by `python scripts/reproduce_paper.py`.

```bash
python scripts/reproduce_paper.py --workers 8 --format cell
```

will divide analyses which accept `--workers` into 8 parallel jobs and merge their results automatically. This will speed things up :)

## Licenses

Licensing and credits: [LICENSE](LICENSE), [THIRD_PARTY.md](THIRD_PARTY.md).