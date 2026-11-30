# Spatial-manifolds paper

Code for reproducing the paper from processed recordings or archived analysis results. Adapted from [spatial-manifolds, revision 7dac0e2](https://github.com/yz753/spatial-manifolds/tree/7dac0e2807cd44f126b13fb272136fce5516e4c6). The original repository is unchanged.

## Folders

| Folder | What it contains |
| --- | --- |
| `scripts/` | User-facing commands and study programs grouped by topic. `analysis_steps.py` lists their execution order. |
| `src/spatial_manifolds/` | Reusable scientific methods grouped by topic, plus shared loading and plotting helpers. `grid/` includes its original scoring licence. |
| `configs/` | Local data paths and shared scientific settings. |
| `paper/` | `figure_code/`, manuscript text/captions in `manuscript/`, drawings in `assets/`, and manuscript exporters in `build/`. `figure_manifest.json` maps figure IDs to scripts and panel boundaries. |
| `results/` | Archived inputs in `reference/`; working outputs in `development/` or your chosen run. Excluded from Git. |
| `tests/`, `.github/` | Synthetic tests and automatic checks on GitHub. |
| `notebooks/exploratory/` | Two optional historical explorations, never required by the paper commands. |

Code follows three simple roles:

| Location | What belongs here |
| --- | --- |
| `src/spatial_manifolds/<topic>/` | Reusable calculations, models, per-session methods and data-loading helpers. No study-wide runs or command-line parsing. |
| `scripts/<topic>/` | Study programs: choose sessions, call the methods, calculate the paper's summaries and write outputs. Use the entry-point commands below to run them. |
| `paper/figure_code/` | Publication figure compositions and their figure-specific helpers. |

Topics include anchoring, attractor models, behaviour, connectivity, curation,
decoding, LFP, manifold and pupil. For example, the anchoring classifier lives in
`src/spatial_manifolds/anchoring/classifier.py`; the program that applies it across
the study lives in `scripts/anchoring/build_anchoring_labels.py`.
`toroidal.py` remains in `src/spatial_manifolds/manifold/`.

Within the library, `grid/`, `glms/` and `tuning_scores/` hold scoring and modelling
methods; `data/` holds recording/session helpers; `plotting/` holds reusable panel
export; and `common/` holds paths and general utilities. Only `__init__.py` sits at
the package root. Scripts and figures import methods from the library; the library
does not import study scripts. Command execution and archived-input preparation
are shared through `scripts/_execution.py` and `scripts/_reference.py`.

Each output run contains `analysis/` (results by topic), `figures/` (main, supplementary, extra and individual panels), `manuscript/`, `logs/`, and temporary files in `.work/`. `input_source.txt` says whether the run started from archived results or recordings. Recordings stay on DataStore. There is no separate data folder or checksum inventory in Git.

## Setup

From the repository root, with [uv](https://docs.astral.sh/uv/getting-started/installation/) installed:

```bash
uv sync --locked --extra analysis --extra manuscript --extra dev
source .venv/bin/activate
cp configs/paths.example.toml configs/paths.local.toml
```

Edit `configs/paths.local.toml` for your DataStore and output paths. Add `--extra anatomy` to installation for atlas/3D figures.

## Redraw figures from existing results

**The current local copy is already prepared.** On another machine, import the archived inputs once:

```bash
python scripts/prepare_data.py --download
# Or read them from an existing original checkout:
python scripts/prepare_data.py --source /path/to/spatial-manifolds
```

This copies archived analyses into the working run; it does not reanalyse recordings. Use `prepare_data.py` without either option if `results/reference/` already exists. It will refuse to overwrite existing working analyses.

```bash
python scripts/generate_figures.py --figure fig06 --full
python scripts/generate_figures.py --figure fig06 --panel A C
python scripts/generate_figures.py --figure fig06 --both
python scripts/generate_figures.py --figure figs06 --both
```

Main IDs: `fig01`–`fig10`. Supplements: `figs01`–`figs19`, plus `figs15b`. Extras: `fige01`–`fige04`. `--panel` without letters exports all panels; S14 is unlettered, so use `--full`. Use `--figure all --list` to see the registry.

Some figures also need recordings or additional caches. Add `--from-reference` to export an archived figure instead; these go into `reference_exports/`. Panels are crops of the same complete composition. The archived E1 source is raster-only.

## Reanalyse recordings

This requires processed NWB/LFP recordings, sorting-analyzer data and the archived first-pass classification table. Raw-acquisition preprocessing remains in the original repository.

```bash
python scripts/run_analysis.py --run reproduction
```

The full command needs a new, empty run. It executes `scripts/analysis_steps.py` in order and stops on errors. `--list` shows the steps; `--only labels` runs only that named step, assuming its earlier inputs already exist. There is no automatic dependency or build-cache engine. After changing scientific settings, use a new run so old analysis caches are not reused.

To draw from those results, add `--run reproduction` to the figure or manuscript command. Otherwise commands use `development`.

## Manuscript and tests

```bash
python scripts/build_manuscript.py --format cell
python scripts/build_manuscript.py --format cell --from-reference
python scripts/run_tests.py
```

The first manuscript command needs the complete set of newly drawn figures; the second uses archived figures. Use `--format docx` for Word. Commands write ordinary logs; rerun the relevant analyses and figures after edits.

## Validation limits

The fast tests cover scientific helpers, trial IDs, inclusion rules, command failures and panel export. `tests/fixtures/anchoring_reference.json` contains synthetic rate maps and the original implementation’s labels: it checks that refactoring preserves behaviour, not that the labels are biological ground truth. Figure 10 and reference exports were rechecked after simplifying the commands; full DataStore reanalysis remains unverified. Supplementary panel crops and final manuscript layouts still need visual review.

The earlier migration corrected population inclusion (GC/NGS/NS), retained original trial IDs, made atlas/ISI curation order explicit, and stopped unexpected batch errors from silently dropping sessions. These changes still need comparison against the full dataset. Many scientific programs retain their original procedural structure. The simplification changes execution and organisation, not the calculations.

Licensing and credits are in `LICENSE` and [THIRD_PARTY.md](THIRD_PARTY.md).
