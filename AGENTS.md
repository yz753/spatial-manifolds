# Publication repository working rules

Preserve scientific behaviour unless a change is explicitly identified and validated. Never modify the original spatial-manifolds checkout as part of work in this repository. Treat existing results as historical records; do not silently overwrite them. Never commit recordings, local path configuration or generated outputs.

Use the normal Python entry points in `scripts/`; no notebook is a required build dependency. Keep failed/partial runs distinguishable from complete runs. Run `python scripts/run_tests.py` and the undefined-name check after code changes. Full-data validation is a separate requirement from fast tests.

Prioritise readability and the minimum code needed to reproduce the paper. Use explicit commands and ordinary functions. Do not add checksum inventories, automatic build caches, task-status frameworks or duplicated documentation without a concrete need. Keep scientific changes separate from structural simplification.

Keep reusable methods in topic folders under `src/spatial_manifolds/`; only `__init__.py` belongs at the package root. Put study-specific session loops, result writing and analysis programs under `scripts/<topic>/`, with user-facing entry points directly under `scripts/`. Put publication compositions and figure-specific helpers in `paper/figure_code/`. Shared scientific functions belong in the library, not in scripts imported by other scripts. The library must not import study scripts, parse command-line arguments or start study-wide analyses on import.

Write numerical outputs directly to results/analysis/, inference reports to results/stats/, and logs to results/logs/. Publication figures go to paper/figures/; compiled manuscripts go to paper/manuscript/build/. There is no run-name layer. Require explicit analysis selection; never start an implicit full-dataset local sweep. Keep scheduler code out of scientific methods.

Scientific calculations must trace to executable code in the original repository, including source cells extracted as ordinary Python. Manuscript prose alone does not authorize reconstructing a missing analysis. Report the gap instead. New configuration, command wrappers and tests are allowed but must not introduce scientific methods or silently change cohorts, thresholds or model specifications.

Explicit exception: the user authorised `scripts/stats/gamma_event_models.py` as a reconstructed analysis. Keep its assumptions and pending validation visible; do not describe it as recovered original code or extend this exception to other scientific methods.
