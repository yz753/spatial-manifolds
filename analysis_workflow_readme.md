# Analysis pipeline to reproduce the paper

**Use this guide for the current paper: main figures, supplementary figures, numerical data, tables, statistics and results reported only in the text.** Analyses not used by the paper have their own [additional-analysis guide](additional_analyses.md). They are not a required second part of this pipeline.

The scope follows [main.md](paper/manuscript/main.md), [methods.md](paper/manuscript/methods.md), [captions.json](paper/manuscript/captions.json) and the `main`/`supplementary` entries in [figures.json](configs/figures.json). Main figures are `fig01`–`fig10`; supplements are `figs01`–`figs19` plus `figs15b`. **E1–E4 are extra figures, not paper supplements.** Despite its filename, `paper/manuscript/supplement.md` contains removed analyses and builds the extra document, not the paper's supplementary figures.

Run from the repository root after [setup](README.md#setup). Edit `configs/paths.local.toml`; it overrides `configs/paths.example.toml`. File templates are in `configs/files.toml`. Commands and their order are defined in [configs/analysis_steps.toml](configs/analysis_steps.toml); `run_analysis.py` executes only the selected analysis; `scripts/reproduce_paper.py` runs the complete implemented sequence.

## 1. Execution environment

The original repository includes Eddie launchers for recording formatting and generic tuning scores, as well as the encoding assays and shifted-border scoring. This workflow starts from supplied formatted recordings and per-session tuning scores, so the upstream formatting/scoring jobs are not rerun here. The older formatter/scorer uses a different schema from the paper inputs; it is not a drop-in producer for them. The encoding and shifted-border launchers remain available. The encoding-assay and shifted-border outputs are not inputs to the current main/supplementary figure pipeline; their Eddie table and complete commands are in the [additional-analysis guide](additional_analyses.md#1-execution-environment). The paper's v2 classifier computes its own border scores; do not replace it with the separate Eddie classification/scoring branch.

All analyses in this paper workflow can be run on a local machine; none requires Eddie once the agreed processed inputs are supplied. The original paper programs use ordinary Python execution, including local worker processes. This is not a claim that every dataset fits in laptop memory. The same explicit workloads can be scheduled on a compute node; no scientific calculation is replaced by the scheduler.

## 2. Inputs and completion rules

Start with sorted/curated spikes and formatted behavioural NWB recordings, registered anatomy and sorting-analyzer files for waveforms. **The agreed supplied inputs also include the existing 1 kHz LFP/theta files, per-session shifted tuning-score tables and extracted eye landmarks in NWB.** This repository starts from these outputs; it does not recreate those three upstream procedures or train the eye-tracking network. LFP spectra, pupil radius/quality filtering, classification, anchoring, statistics and figures are calculated downstream here.

Set `nwb`, `lfp` and `cluster_anatomy` in `configs/paths.local.toml`. Under `nwb`, each `M<mouse>/D<day>/<session>/` directory supplies the behavioural NWB, cluster NPZ and `tuning_scores/` files named in `configs/files.toml`. The legacy classifier uses shifted grid, spatial-information, speed and head-direction scores plus the theta-index table. Manual-smoothing grid/information tables take precedence where supplied, as in the original. Its optional VR ramp/speed/information annotations use the original per-session tables too; missing optional annotations are reported in its log. These inputs are per-session measurements, not imported final classification or figure tables. Eye examples also require raw videos and crop coordinates; histology compositions need the authored images. Anatomical-boundary estimation computes LFP spectra if absent.

Use fresh configured output locations for a refactor rerun: some programs reuse existing session files. Keep historical results separately. These commands do not import old analysis outputs.

Wait for every required worker and, on Eddie, every stage-out job to succeed before running a consumer or merge. Check logs and expected session counts; a returned command or an empty `qstat` is not proof that the full cohort succeeded.

Numerical tables and arrays go to `results/analysis/`, grouped by topic; statistical reports go to `results/stats/`, logs to `results/logs/`. The statistics stage saves numerical comparisons in CSV/JSON; execution messages stay in the logs. Intermediate drawing files go to `results/.work/`. Paths can be changed in the local configuration.

**Restored calculations and remaining validation:**

- `legacy_cell_classifications` restores the original regional and no-region classification tables, including the `travel` lag used by Figure 9. Figures 4, S7 and S8 also use these tables; the v2 classifier remains separate. The original cohort and classification rules are preserved. Grid-module grouping retains the original handling of missing geometry, including its in-place filtering; no new membership rule is introduced. Missing required recordings/scores stop the build before either table is written.
- `pupil_and_gaze` retains the original state-pure ±4-trial transition profiles; the statistics stage writes their tests to `results/stats/pupil_transitions.csv`. The obsolete ±8-trial calculation no longer overwrites its output.
- **TODO 1:** implement and verify the pupil–performance decile analysis and linear/quadratic mixed models. The original pupil measurements and transition tests are available. The subsampling/calibration table only justifies the retained inclusion threshold; regenerating it is not required to run the pupil pipeline.
- **TODO 2:** check the newly reconstructed gamma-event LMM specifications and results. This is an explicitly authorised new statistical analysis, not recovered original fitting code. Original gamma-event extraction is unchanged. Its event-duration convention and the manuscript statistics must be reconciled during this review.
- The original gamma detector uses a minimum event length based on the band's **upper edge**, while Methods says its centre frequency. Extraction is preserved; resolve this discrepancy before publication. The refactor does not alter detection to match prose.
- Some Methods counts and editorial notes describe different analysis versions. Rerun the retained calculations, check cohort counts and reconcile the text. Rebuilding a document does not update its literal numbers. The speed-gain figure retains the original literal theta reference; check it manually against the rerun.

## 3. Run analyses in order

For the full implemented workflow in one command, including the later figure, reporting and manuscript steps:

```bash
python scripts/reproduce_paper.py
```

Add `--workers N` for concurrent workers in supported analyses. All three manuscript formats are built by default; `--format cell`, `--format nature` or `--format docx` selects one. `--check` checks input locations and fresh output folders without running analyses. Configure empty/new `results`, `figures` and `manuscript_build` locations first: existing outputs are not deleted or reused by this command. The statistical TODOs and numerical validation requirements in section 2 still apply.

The commands below are the equivalent manual workflow.

Follow the sequence below, waiting for required inputs to finish. Independent branches are listed in a consistent order without implying that every earlier calculation is their prerequisite. The curation sequence applies ISI exclusion before and after anatomical relabelling, as in the original rebuild procedure.

The worker commands below use `--workers 1` for a complete workload. Where `--list` marks worker support, use `--workers N` to launch all N workers concurrently and wait for them. Add `--worker K` only to run one selected part. After all workers succeed, run the merge once; `merge_anchoring_labels` must receive the same `--workers N`. Use `&&` when chaining analysis and merge commands so a failed analysis stops the sequence. Connectivity and neighbour-label consumers read worker/session files directly.

### Curation and anatomy

```bash
python scripts/run_analysis.py --analysis probe_contacts
python scripts/run_analysis.py --analysis classify_cell_types --workers 1
# Wait for every corresponding worker to succeed before collecting.
python scripts/run_analysis.py --analysis merge_cell_types
python scripts/run_analysis.py --analysis preserve_atlas_regions
python scripts/run_analysis.py --analysis extract_waveforms --workers 1
# Wait for every corresponding worker to succeed before collecting.
python scripts/run_analysis.py --analysis merge_waveforms
python scripts/run_analysis.py --analysis exclude_isi_violations_before_anatomy
python scripts/run_analysis.py --analysis estimate_anatomical_boundaries
python scripts/run_analysis.py --analysis apply_anatomical_regions
python scripts/run_analysis.py --analysis exclude_isi_violations_after_anatomy
python scripts/run_analysis.py --analysis legacy_cell_classifications
```

### Anchoring labels, population axes and trial tables

```bash
python scripts/run_analysis.py --analysis anchoring_labels --workers 1
# Wait for every corresponding worker to succeed before collecting.
python scripts/run_analysis.py --analysis merge_anchoring_labels --workers 1
python scripts/run_analysis.py --analysis cell_population_agreement
python scripts/run_analysis.py --analysis heldout_population_agreement
python scripts/run_analysis.py --analysis anchoring_behaviour_trials
python scripts/run_analysis.py --analysis open_field_speed_scores
python scripts/run_analysis.py --analysis open_field_theta_index
python scripts/run_analysis.py --analysis unit_summary
python scripts/run_analysis.py --analysis regional_anchoring_behaviour
python scripts/run_analysis.py --analysis trial_rate_map_summaries
python scripts/run_analysis.py --analysis trial_map_shift_null
python scripts/run_analysis.py --analysis trial_firing_rate_speed
python scripts/run_analysis.py --analysis population_coherence_significance
```

### Behaviour and pupil measurements

```bash
python scripts/run_analysis.py --analysis pupil_and_gaze
python scripts/run_analysis.py --analysis eye_video_frames
python scripts/run_analysis.py --analysis anchoring_dependence_by_cell_type
python scripts/run_analysis.py --analysis hit_rate_vs_chance
```

### Attractor measurements and the recorded-session simulation

```bash
python scripts/run_analysis.py --analysis attractor_coherence
python scripts/run_analysis.py --analysis attractor_population_cache
python scripts/run_analysis.py --analysis attractor_trial_types
python scripts/run_analysis.py --analysis attractor_noise_calibration
python scripts/run_analysis.py --analysis attractor_session_simulation
python scripts/run_analysis.py --analysis attractor_speed_cycle
python scripts/run_analysis.py --analysis attractor_reliability
python scripts/run_analysis.py --analysis attractor_multibump
python scripts/run_analysis.py --analysis attractor_coherence_sigma_1bin
python scripts/run_analysis.py --analysis attractor_coherence_sigma_0p01bin
```

### Neighbour-trial prediction and classifier validation

```bash
python scripts/run_analysis.py --analysis neighbour_trial_labels --workers 1
python scripts/run_analysis.py --analysis neighbour_trial_prediction_pc1
python scripts/run_analysis.py --analysis neighbour_trial_prediction_fraction
python scripts/run_analysis.py --analysis neighbour_example_rate_maps
python scripts/run_analysis.py --analysis anchoring_classifier_simulation
python scripts/run_analysis.py --analysis population_state_simulation
```

### Connectivity, regional states and speed coding

```bash
python scripts/run_analysis.py --analysis monosynaptic_connections --workers 1
python scripts/run_analysis.py --analysis regional_state_dimensionality
python scripts/run_analysis.py --analysis theta_frequency_amplitude
python scripts/run_analysis.py --analysis theta_additional_sessions
python scripts/run_analysis.py --analysis speed_theta_coupling
python scripts/run_analysis.py --analysis speed_tuning
python scripts/run_analysis.py --analysis speed_gain_by_state
python scripts/run_analysis.py --analysis regional_speed_theta_coupling
python scripts/run_analysis.py --analysis speed_theta_sliding_windows
```

### LFP, spike timing and gamma controls

```bash
python scripts/run_analysis.py --analysis theta_phase_precession
python scripts/run_analysis.py --analysis spike_theta_phase_locking
python scripts/run_analysis.py --analysis lfp_power_by_state
python scripts/run_analysis.py --analysis lfp_spectra_phase_amplitude_coupling
python scripts/run_analysis.py --analysis gamma_events
python scripts/run_analysis.py --analysis spike_gamma_phase_locking
python scripts/run_analysis.py --analysis gamma_vs_position_decoding_error
python scripts/run_analysis.py --analysis theta_phase_comodulogram
python scripts/run_analysis.py --analysis theta_depth_profile
```

The statistics stage includes `gamma_event_statistics`. It reads the unsharded `gamma_events.csv` and `gamma_by_position.csv` generated by the preceding single-worker command. It fits both gamma bands with a session random intercept, using maximum likelihood. The cue models all include anchoring state and use the same complete-case cohort: first cue/state, then speed and theta frequency, then band amplitude. The position models compare 80–110 cm against the remaining track with speed/amplitude adjustment, first additively and then with zone × cue and zone × state interactions. Position-model rows have equal weight; descriptive profiles use occupancy weights within session. The input column called `power` is mean z-scored Hilbert amplitude. Exact original fitting settings were unavailable; these choices, repeated-measure dependence and convergence diagnostics require review. Outputs are `results/stats/gamma_event_models.csv`, `gamma_event_position_profiles.csv`, `gamma_event_peaks.csv` and the execution transcript. No manuscript values are overwritten.

The trial-map shift null uses the original **10-session** diagnostic subset. The attractor smoothing controls use sigma **1 bin** and **0.01 bin**. Reliability, multiple-bump checks, gamma events, gamma/error coupling and the inconclusive phase-precession test belong here because the current manuscript discusses them, even where they have no dedicated panel. `theta_additional_sessions` adds the original M25 D24 extraction used by consumers that include that session; it is not a general extra-analysis command.

`speed_gain_by_state` and the statistics stage produce the Poisson GLM/ridge results used by Figure S13 and the current speed-gain Results. `speed_tuning` is the earlier OLS/ridge procedure still described under population speed decoding in Methods; it does not replace the GLM. `anchoring_classifier_simulation` writes the original classifier-validation caches; its figure is drawn after the statistics stage.

## 4. Statistics, figures and manuscript

After the analyses above, calculate all paper comparisons, including the numerical results used only in manuscript text:

```bash
python scripts/run_statistics.py --figure paper
```

This runs the statistical programs in `scripts/stats/`, including the anatomical controls/predictor models, gamma-event models, firing-rate report, pupil transition tests and figure comparisons. It also runs the existing ADI, population-size, attractor, speed/theta, regional and gamma/decoding reports formerly printed by measurement scripts. It writes numerical CSV/JSON reports to `results/stats/` and execution logs to `results/logs/`. The model formulas, cohorts, filters and resampling settings are retained. The gamma-model TODO remains unchanged.

[figures.json](configs/figures.json) maps each figure to its drawing program and required statistics. For a targeted rerun, use the same figure ID for both commands, for example:

```bash
python scripts/run_statistics.py --figure fig06
python scripts/generate_figures.py --figure fig06 --full
```

Drawing reads the saved tests, model estimates and bootstrap intervals. It does not refit statistical models or rerun significance tests; missing reports stop the command with instructions. Means, SEMs, correlations used as measurements and classification/model calculations intrinsic to the scientific method remain distinct from group comparisons. After changing an analysis or its filtering, rerun its statistics before drawing.

The firing-rate comparison remains in the paper text although its diagnostic panels are outside the registered figure set. To draw optional rate, pupil-transition, theta-speed, gamma/decoding or session-size diagnostics after the statistics stage:

```bash
python paper/figure_code/fig2_supp_rate.py
python paper/figure_code/pupil_transitions.py
python paper/figure_code/speed_theta_coupling.py
python paper/figure_code/gamma_decoding.py
python paper/figure_code/population_size_confound.py
```

These optional PDFs go to `results/.work/`. The two statistical TODOs remain in section 2; manuscript numbers are not automatically replaced.

Generate every paper figure and its panels:

```bash
python scripts/generate_figures.py --figure paper --both
```

`--figure paper` selects all main and supplementary figures, excluding E1–E4. It expects the analysis outputs and saved statistics to exist. `--figure extra` selects E1–E4; `--figure all` selects both groups. Individual IDs listed in `configs/figures.json` remain available. Figure 2 runs its example-map prerequisite itself; it need not be run twice. `--both` exports full compositions and individual panels; `--panel A C` selects panels A and C, and `--full` exports only the complete figure. Panels are crops of the full composition; figures without panel definitions export only a full figure.

After Figure 6, build the graphical abstract and then the manuscript:

```bash
# Figure 6 must already have produced its example eye frames.
python scripts/run_analysis.py --analysis graphical_abstract_cache
```

```bash
python paper/figure_code/graphical_abstract.py
python scripts/build_manuscript.py --format cell
python scripts/build_manuscript.py --format nature
python scripts/build_manuscript.py --format docx
```

The three manuscript formats are alternatives using the same main/supplementary set. Figure PDFs go to `paper/figures/main/` and `paper/figures/supplementary/`, panels to `paper/figures/panels/`, and documents to `paper/manuscript/build/`. The graphical abstract is built in `results/.work/` for the Cell builder. Its current bar annotations include literal values and also need checking against the rerun.

## 5. Check the outputs

```bash
python scripts/run_tests.py
python tests/compare_results.py --reference /path/to/original/analysis
```

The reference path is your separately preserved original analysis output. Review missing/ambiguous matches and stochastic differences, cohort counts, regenerated figures and every quoted statistic. Fast tests and a successful document build do not establish full-data equivalence. The two statistical TODOs, full-data validation and manuscript reconciliation in section 2 remain necessary before claiming complete numerical reproduction.
