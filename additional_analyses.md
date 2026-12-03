# Additional analyses not used by the paper

**These analyses are not required to reproduce the current paper, its supplementary figures, tables or reported data.** For those outputs use the [paper reproduction pipeline](analysis_workflow_readme.md). This guide covers the separate encoding assays, removed/draft analyses, independent controls and extra figures E1–E4. Keeping code here does not make its results a paper claim.

Some analyses reuse paper-generated classifications, labels or tables. Those are **shared prerequisites**, not extra-only results: run the applicable earlier commands in the [paper guide, section 3](analysis_workflow_readme.md#3-run-analyses-in-order), then the commands here. The two guides partition analysis-specific commands; shared producers are documented once.

Run from the repository root after [setup](README.md#setup-and-data). Edit `configs/paths.local.toml`; it overrides `configs/paths.example.toml`. File templates are in `configs/files.toml`. Commands and their order are defined in [configs/analysis_steps.toml](configs/analysis_steps.toml); the runner executes only the selected command, never its prerequisites automatically.

The `additional_steps` list defines the ordinary analyses below. Eddie cohorts/batches are defined separately in [scripts/analysis_jobs.py](scripts/analysis_jobs.py). Figures E1–E4 and the removed text in [supplement.md](paper/manuscript/supplement.md) build a separate extra document; they are not supplementary material for the current paper. The cell-number encoding methods in that text are explicitly marked orphaned: no current Results section cites them.

## 1. Execution environment

The Eddie jobs and their scientific aims are:

| Analysis | Aim |
|---|---|
| `classify_encoding_cells` | Cell-type classification and target-cell ordering for the encoding jobs. |
| `encoding_cell_number_vr` | Neural encoding in VR: test how prediction of a cell's firing improves as more predictor cells are included. |
| `encoding_cell_number_open_field` | The same cell-number encoding analysis in the open field (OF1). |
| `encoding_medial_lateral_non_grid_vr` | Compare medial and lateral non-grid spatial cells as predictors of neural firing in VR. |
| `encoding_medial_lateral_non_grid_open_field` | The same medial/lateral encoding comparison in the open field (OF1). |
| `encoding_pairwise_vr` | Pairwise neural encoding: test how well one cell predicts another's firing in VR. |
| `encoding_pairwise_open_field` | The same pairwise encoding analysis in the open field (OF1). |
| `encoding_parameter_validation` | Evaluate XGBoost encoding-model parameters using M29 D23. |
| `shifted_border_scores` | Identify border-related firing in OF1 and OF2 using border scores and shifted controls. |
| `encoding_all_assays` | Submit all six encoding assays and parameter validation together; this is a shortcut, not another analysis. |

All remaining analyses run on the local machine.

The classification preparation is new to this refactor and sizes the original encoding batches. `encoding_all_assays` is an alternative shortcut for the six assays plus parameter validation: use it instead of their individual submissions, not in addition. All other execution assignments follow the original launchers. A local launch does not imply that a full-cohort workload is small; use appropriate computing resources. `run_eddie.py` can also schedule the ordinary commands without changing their methods.

## 2. Inputs and completion rules

Use the processed recordings described in the main README. The Eddie encoding branch additionally needs the original cluster-anatomy table and per-session shifted grid, spatial-information, speed, head-direction and theta-index tables under `tuning_scores/`. These per-session scores are supplied inputs at the agreed starting point, as in the paper workflow. The shifted-border jobs do not generate those other tuning scores, and the v2 classifier is not an equivalent input.

For analyses sharing paper data, first complete the relevant branches in the paper guide: curation/anatomy and anchoring/trial/unit tables; pupil for pupil controls; theta extraction and speed tuning for speed/LFP controls; attractor coherence/cache for population-search controls; connectivity for synaptic-phase analyses. Independent Eddie encoding, model demos and the separate multi-context dataset do not require the entire paper pipeline.

Use fresh configured output locations for a refactor rerun: some programs reuse existing session files. Keep historical results separately. These commands do not import old analysis outputs.

Wait for every required worker and, on Eddie, every stage-out job to succeed before running a consumer or merge. Check logs and expected session counts; a returned command or an empty `qstat` is not proof that the full cohort succeeded.

Numerical tables and arrays go to `results/analysis/`, grouped by topic; statistical reports go to `results/stats/`, logs to `results/logs/`. Some analyses print statistics into their execution logs. Intermediate drawing files go to `results/.work/`. Paths can be changed in the local configuration.

Additional unresolved dependencies:

`grid_module_coherence` uses the paper workflow's restored `legacy_cell_classifications` output (`cell_type` and `grid_module`). Complete that shared prerequisite first.

Still unresolved:
- `cross_region_encoding_summary` needs `cross_region/xr_full*.csv`; the original fitting programs exist under `AnchorDynamics2026/cross_region/xr_full.py` and `xr_full2.py`, but are not connected to this additional workflow, and the summary warns if cerebellar targets are absent.
- `rnn_open_field_rate_maps` needs the external GridPatternFormation model code, a trained net7 checkpoint, place-cell/grid-score files and PyTorch; no training command is supplied.
- `manifold_embeddings_and_topology` imports external CEBRA/ripser implementations not installed by the standard setup.

These are downstream commands with missing upstream work, not complete recording-to-result pipelines. No archived results are substituted for missing producers.

## 3. Run analyses in order

### Eddie encoding and border-score jobs

On Eddie, install the environment and set `paths.results` to persistent storage and `paths.eddie_scratch` to your own scratch location. The checkout, Python environment and path configuration must be visible on compute nodes. Remove `--submit` from any line to preview it without submitting.

The original master submitted parameter validation first; its settings do not automatically tune the other jobs. Validation and border scoring are independent of the new batch-sizing preparation. Run:

```bash
python scripts/run_eddie.py --analysis encoding_parameter_validation --submit
python scripts/run_eddie.py --analysis shifted_border_scores --submit
python scripts/run_eddie.py --analysis classify_encoding_cells --submit
qstat
```

**Wait for the encoding classifications and their stage-out jobs to finish successfully.** Then submit each original assay (the order below follows the original master):

```bash
python scripts/run_eddie.py --analysis encoding_cell_number_open_field --submit
python scripts/run_eddie.py --analysis encoding_cell_number_vr --submit
python scripts/run_eddie.py --analysis encoding_medial_lateral_non_grid_open_field --submit
python scripts/run_eddie.py --analysis encoding_medial_lateral_non_grid_vr --submit
python scripts/run_eddie.py --analysis encoding_pairwise_open_field --submit
python scripts/run_eddie.py --analysis encoding_pairwise_vr --submit
qstat
```

Wait for all compute and stage-out jobs before using their results. The original cohorts and batch sizes are preserved: 50 target cells for cell-number assays, 30 for medial/lateral assays, 5 for pairwise assays; final batches can be smaller. Original resource requests are 16 slots, 19 GB **per slot**, 47:59:59 for encoding; border uses 16 GB per slot and 23:59:59. The adapter can also submit the local Python analyses, but those analyses do not require Eddie.

Successful outputs are staged under `results/analysis/encoding/<analysis>/`, `classification/encoding/` and `grid/border/`. No manual collection command is needed for these staged jobs. If your figure machine does not share that storage, transfer the newly calculated output directories while preserving their relative layout.

Alternatively, after classification and its stage-out succeed, replace the individual encoding/validation submissions with:

```bash
python scripts/run_eddie.py --analysis encoding_all_assays --submit
```

Border scoring remains a separate submission. Outside Edinburgh, use the same scientific entry point in your scheduler. For example, **one** VR batch, not the whole study:

```bash
python scripts/run_analysis.py --analysis encoding_cell_number_vr --mouse 29 --day 23 --cell-start 0 --cell-end 50
```

Here 0–50 selects target-cell indices 0–49 in the classification order. Full-cohort commands above expand all batches; this single-batch example is not a substitute for them. The Eddie encoding branch and the paper v2 branch in the paper guide use different classification methods and outputs; there is no automatic merge between them.

### Other analysis commands

Complete the applicable shared prerequisites in section 2 first, then follow the order within each branch below. The branches are independent unless an input dependency is stated. Do not run the paper's figure/manuscript build merely to start these additional calculations.

The worker commands below use `--workers 1` for a complete workload. Where `--list` marks worker support, use `--workers N` to launch all N workers concurrently and wait for them. Add `--worker K` only to run one selected part. After all workers succeed, run the merge once; `merge_anchoring_labels` must receive the same `--workers N`. Use `&&` when chaining analysis and merge commands so a failed analysis stops the sequence. Connectivity and neighbour-label consumers read worker/session files directly.

### Position decoding and pupil disengagement

```bash
python scripts/run_analysis.py --analysis position_decoding
python scripts/run_analysis.py --analysis pupil_disengagement
```

### Unexpected-speed theta analysis

```bash
python scripts/run_analysis.py --analysis theta_unexpected_speed
```

### Attractor demos, open-field encoding and alternative theta statistics

```bash
python scripts/run_analysis.py --analysis gated_attractor_ring_simulation
python scripts/run_analysis.py --analysis gated_attractor_sheet_simulation
python scripts/run_analysis.py --analysis encoding_open_field_tuning --workers 1
# Wait for every corresponding worker to succeed before collecting.
python scripts/run_analysis.py --analysis merge_open_field_tuning
python scripts/run_analysis.py --analysis open_field_tuning_examples
python scripts/run_analysis.py --analysis theta_state_mixed_models
```

### Additional anchoring controls and example selection

```bash
python scripts/run_analysis.py --analysis anchoring_score
python scripts/run_analysis.py --analysis neighbour_example_selection
python scripts/run_analysis.py --analysis grid_drift_vs_remapping
python scripts/run_analysis.py --analysis grid_phase_diffusion_model
python scripts/run_analysis.py --analysis cue_rescue
python scripts/run_analysis.py --analysis visual_graded_anchoring
python scripts/run_analysis.py --analysis regional_axis_coherence
python scripts/run_analysis.py --analysis regional_spatial_information
python scripts/run_analysis.py --analysis anchoring_transition_triggers
```

### Attractor search and model controls

```bash
python scripts/run_analysis.py --analysis attractor_population_search
NULL=1 python scripts/run_analysis.py --analysis attractor_population_search
python scripts/run_analysis.py --analysis attractor_search_position_controls
NULL=1 python scripts/run_analysis.py --analysis attractor_search_position_controls
python scripts/run_analysis.py --analysis attractor_search_drift_controls
NULL=1 python scripts/run_analysis.py --analysis attractor_search_drift_controls
python scripts/run_analysis.py --analysis attractor_recruited_cell_examples
python scripts/run_analysis.py --analysis attractor_phase_structure
python scripts/run_analysis.py --analysis grid_module_coherence
python scripts/run_analysis.py --analysis gated_attractor_parameter_scan
python scripts/run_analysis.py --analysis two_loop_simulation
```

### Manifold analyses

```bash
python scripts/run_analysis.py --analysis manifold_trial_maps
python scripts/run_analysis.py --analysis manifold_track_alignment
python scripts/run_analysis.py --analysis manifold_time_binned_activity
python scripts/run_analysis.py --analysis manifold_embeddings_and_topology
python scripts/run_analysis.py --analysis grid_population_template_matching
```

### Theta-cycle components and spike/LFP relationships

```bash
python scripts/run_analysis.py --analysis theta_cycle_spectra
python scripts/run_analysis.py --analysis theta_spectral_components
python scripts/run_analysis.py --analysis theta_components_position_decoding
python scripts/run_analysis.py --analysis monosynaptic_oscillation_phase
python scripts/run_analysis.py --analysis gamma_envelope_firing_rate
python scripts/run_analysis.py --analysis gamma_peak_theta_phase
python scripts/run_analysis.py --analysis cross_region_gamma_coherence
```

### Speed and theta controls

```bash
python scripts/run_analysis.py --analysis speed_tuning_summary
python scripts/run_analysis.py --analysis unexpected_speed_firing
python scripts/run_analysis.py --analysis speed_unique_encoding
python scripts/run_analysis.py --analysis speed_position_encoding_controls
python scripts/run_analysis.py --analysis speed_encoding_hinman
python scripts/run_analysis.py --analysis speed_unique_encoding_hinman
python scripts/run_analysis.py --analysis speed_encoding_rate_controls
python scripts/run_analysis.py --analysis open_field_speed_cells_by_state
python scripts/run_analysis.py --analysis speed_interneurons_by_state
python scripts/run_analysis.py --analysis population_rate_speed
python scripts/run_analysis.py --analysis speed_theta_time_course
python scripts/run_analysis.py --analysis theta_gamma_mechanism_controls
python scripts/run_analysis.py --analysis theta_session_examples
```

### VR encoding and anatomy checks

```bash
python scripts/run_analysis.py --analysis encoding_vr_linear_nonlinear
# Wait for every corresponding worker to succeed before collecting.
python scripts/run_analysis.py --analysis merge_vr_linear_nonlinear
python scripts/run_analysis.py --analysis anatomical_boundary_unsupervised
python scripts/run_analysis.py --analysis lfp_anatomical_boundary_profiles
```

### Additional pupil diagnostics

```bash
python scripts/run_analysis.py --analysis pupil_head_movement_diagnostics
python scripts/run_analysis.py --analysis pupil_stationary_epochs
python scripts/run_analysis.py --analysis pupil_state_decoding
```

### Multi-context behaviour (separate dataset)

Set `paths.mcvr` to the separate processed multi-context VR NWB dataset. This is not the main paper recording directory.

```bash
python scripts/run_analysis.py --analysis multicontext_anchoring_labels
python scripts/run_analysis.py --analysis multicontext_stop_learning
python scripts/run_analysis.py --analysis multicontext_anchoring
```

### Analyses with unresolved upstream producers

```bash
python scripts/run_analysis.py --analysis cross_region_encoding_summary
python scripts/run_analysis.py --analysis rnn_open_field_rate_maps
```

Run both the real and shuffled (`NULL=1`) attractor searches before their matching controls; recruited-cell examples use the real search. `grid_drift_vs_remapping` precedes its phase-diffusion fit. The manifold and theta-cycle chains are listed producer first. `speed_theta_time_course` reads the sliding-window summary generated in the paper guide.

For open-field encoding, the original local launcher used eight workers: use `--workers 8` without `--worker`, wait for success, then run `merge_open_field_tuning` once. The one-worker invocation above expresses the same full workload. The VR linear/nonlinear collector can omit missing session files, so verify every expected file and worker log before merging. The speed rate-control program uses its original 20-session diagnostic subset. `theta_state_mixed_models` is an alternative statistical analysis, not the producer of the currently quoted theta tests.

For optional waveform inspection after the paper's extraction and merge:

```bash
python scripts/curation/view_waveforms.py M29D23_OF1
```

This inspection utility writes its default PDF in the current directory; it is not a further cohort analysis.

## 4. Figures, tables, data and extra document

Analysis commands above write their own numerical files and diagnostic plots/reports. They do not all contribute to E1–E4, and there is no extra manuscript covering every exploratory result. Figure E1 uses the open-field encoding decomposition; E2–E4 use the shared curation/anatomy/anchoring/regional outputs. The six Eddie neural encoding assays are independent of that figure set.

Once those figure inputs are complete:

```bash
python scripts/run_statistics.py --figure extra
python scripts/generate_figures.py --figure extra --both
python scripts/build_manuscript.py --format extra
```

`--both` exports full figures and separate panels; use `--full` for a complete figure only, or `--panel` (optionally followed by letters) for panels. These are crops from the composition. Figures go to `paper/figures/extra/`, panels to `paper/figures/panels/`, and the extra document to `paper/manuscript/build/`. Statistical programs write numerical CSV/JSON reports to `results/stats/`; drawing logs go to `results/logs/`. Drawing reads saved comparisons and does not rerun the tests. `--figure extra` selects E1–E4 and expects their analysis inputs and saved statistics to exist; it does not run the analysis commands above. Individual figure IDs still work. `--figure paper` selects main/supplementary figures, and `--figure all` includes both groups.

For the retained pupil-disengagement diagnostic, first run its measurement command in section 3, then:

```bash
python scripts/run_statistics.py --analysis pupil_disengagement
python paper/figure_code/fig6_supp_disengagement.py
```

`python scripts/run_statistics.py --list` lists the other retained diagnostic comparison programs. Their names match the corresponding drawing filenames (for example, `--analysis fig6_layouts` before drawing `fig6_layouts.py`). These diagnostics are separate from E1–E4; `--figure extra` runs only the statistics needed for that four-figure set. `--figure all` covers both registered sets and the paper's text reports, not every diagnostic.

## 5. Check the outputs

```bash
python scripts/run_tests.py
python tests/compare_results.py --reference /path/to/original/analysis
```

Compare only against corresponding original analyses, with matching cohorts and settings. Review missing/ambiguous files, stochastic variation and expected session counts. Fast tests do not demonstrate numerical equivalence or resolve the missing producers listed above. These outputs remain separate from the paper's reported results.
