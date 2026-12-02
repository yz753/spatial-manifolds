# Spatial-manifolds

Analysis code and publication materials for the spatial-manifolds study. Reusable methods are in `src/`; study programs are in `scripts/`. The same scientific programs run inside Eddie jobs or another institution's computing environment.

# **TODO: Redo pupil engagement inverted U, there's no code doing the described analysis in original branch**

# **TODO: Check the reconstructed gamma-event LMMs and validate their results against the manuscript.**

## Folders

```text
src/spatial_manifolds/    Reusable methods, grouped by scientific topic
scripts/                 Analysis commands and study programs
  encoding/, decoding/   Neural prediction and position decoding
  curation/, ...         Classification and other study analyses
  stats/                 Statistical analyses
  eddie/                 Eddie-specific submission and transfer code
  manuscript/            Manuscript builders
configs/                 Input paths, filenames, shared parameters and command lists
results/                 Generated numerical outputs; ignored by Git
  analysis/              Tables and arrays, grouped by analysis topic
  stats/                 Statistical reports and figure-program transcripts
  logs/                  Execution logs and scheduler scripts
paper/
  figure_code/           Publication compositions and plotting helpers
  assets/                Authored illustrations
  figures/               Generated full figures and individual panels; ignored by Git
  manuscript/            Manuscript text, captions and references
    build/               Generated PDF/DOCX documents; ignored by Git
tests/                   Fast tests and the refactor-comparison tool
```

There is no run-name subfolder. Temporary drawing/build files use `results/.work/`. Existing historical output directories are not moved or imported automatically.

## Setup and data

From the repository root:

```bash
uv sync --locked --extra analysis --extra manuscript --extra dev
source .venv/bin/activate
cp configs/paths.example.toml configs/paths.local.toml
```

Edit `configs/paths.local.toml` for your processed NWB recordings, cluster files, LFP, anatomy and output locations. Local settings override `paths.example.toml`. Recordings stay outside Git. The supplied starting inputs include formatted NWB/sorted spikes, 1 kHz LFP/theta, per-session tuning-score tables and extracted eye landmarks. Their upstream generation is outside this workflow; downstream measurements and statistics are recomputed here.

For anatomy figures, also install the anatomy dependencies and atlas:

```bash
uv sync --locked --extra analysis --extra manuscript --extra dev --extra anatomy
brainglobe install -a allen_mouse_10um
```

## Choose the workflow

- **[Analysis pipeline to reproduce the paper](analysis_workflow_readme.md)** — the current main figures, supplementary figures, underlying data, tables, statistics, text-only reported analyses and manuscript. Start here to reproduce the paper. The supplied inputs, restored calculations and missing original implementations are listed explicitly.
- **[Additional analyses not used by the paper](additional_analyses.md)** — the separate neural encoding assays, other unused analyses and extra figures E1–E4. These are not required to reproduce the paper. This guide includes the original Eddie jobs, an aims table and complete submission commands.

Both guides give full commands in dependency order. Additional analyses that reuse paper classifications or labels link to those shared prerequisites. **Supplementary figures belong to the paper workflow; extra figures do not.** Despite its filename, `paper/manuscript/supplement.md` contains removed analyses for the separate extra document.

## Run an analysis

`run_analysis.py` runs **one explicit workload**. It never starts the whole paper or runs prerequisites automatically. `--list` displays available commands from both workflows; availability does not mean a command is used in the paper. The `steps` and `additional_steps` lists in [configs/analysis_steps.toml](configs/analysis_steps.toml) match the two guides.

```bash
python scripts/run_analysis.py --list
python scripts/run_analysis.py --analysis probe_contacts --check
python scripts/run_analysis.py --analysis probe_contacts

# One classification worker; run all indices 0–7 before merging:
python scripts/run_analysis.py --analysis classify_cell_types --worker 0 --workers 8
python scripts/run_analysis.py --analysis merge_cell_types
```

`--list` marks commands supporting workers. Follow the selected guide for all workers, collection steps and prerequisites; a single worker is not a full rerun. The original Eddie launchers are documented in the additional-analysis guide. `run_eddie.py` can also submit ordinary study commands; other institutions can schedule the same Python programs using their own scheduler. The scheduler does not change the scientific method.

## Statistics, figures and manuscript

Statistical programs use existing analysis results. For example:

```bash
python scripts/run_analysis.py --analysis speed_gain_summary
python scripts/generate_figures.py --figure fig06 --full
python scripts/generate_figures.py --figure fig06 --panel A C
python scripts/generate_figures.py --figure fig06 --both
python scripts/generate_figures.py --figure figs06 --both
python scripts/build_manuscript.py --format cell
```

Use the paper guide for the complete main/supplementary figure sequence and the additional guide for E1–E4. `--figure all` includes both sets, so it is not a paper-only build. `--format extra` builds the separate extra document; `cell`, `nature` and `docx` use the paper figure set.

Figures go to `paper/figures/{main,supplementary,extra}/`; panels go to `paper/figures/panels/`. Main IDs are `fig01`–`fig10`, supplements `figs01`–`figs19` plus `figs15b`, and extras `fige01`–`fige04`. `--panel` without letters exports all panels; panels are crops of the full composition. Use `--format docx` for Word. Some figure programs still calculate statistics: their console reports are saved in `results/stats/`. Analysis diagnostics remain in their outputs/logs, not all statistical estimates have separate machine-readable tables.

## Validate the refactor

```bash
python scripts/run_tests.py
python tests/compare_results.py --reference /path/to/original/analysis
```

The comparison reads original outputs without copying them into the new analysis. It matches unchanged relative paths and uniquely named moved files, and reports ambiguous/missing files. Tolerances in `configs/comparison.toml` cover numerical roundoff; they do not excuse stochastic differences. Keep original results separately and use fresh configured output locations when validating changed code. Batch outputs are protected unless explicitly resumed; other explicitly selected analysis commands may replace their own outputs.

**Full-data equivalence is not yet verified.** The legacy classification tables and travel lags now have their original producer, and the state-pure pupil transitions are retained. The pupil–performance models remain to be implemented. Gamma-event LMMs are now explicitly reconstructed and await scientific/result validation, as marked above. The pupil calibration table is a supporting threshold check, not an input required by the pupil pipeline. Follow the paper guide for the supplied-input boundary and remaining manuscript discrepancies. Full-data reruns, numerical comparisons and final visual checks remain necessary; document builds do not update literal manuscript numbers.

Licensing and credits: [LICENSE](LICENSE), [THIRD_PARTY.md](THIRD_PARTY.md).
