# Publication repository working rules

Preserve scientific behaviour unless a change is explicitly identified and validated. Never modify the original spatial-manifolds checkout as part of work in this repository. Treat `results/reference/` as an immutable historical reference, not freshly reproduced science. Never commit recordings, local path configuration or generated output runs.

Use the normal Python entry points in `scripts/`; no notebook is a required build dependency. Keep failed/partial runs distinguishable from complete runs. Run `python scripts/run_tests.py` and the undefined-name check after code changes. Full-data validation is a separate requirement from fast tests.

Prioritise readability and the minimum code needed to reproduce the paper. Use explicit commands and ordinary functions. Do not add checksum inventories, automatic build caches, task-status frameworks or duplicated documentation without a concrete need. Keep scientific changes separate from structural simplification.

Keep reusable methods in topic folders under `src/spatial_manifolds/`; only `__init__.py` belongs at the package root. Put study-specific session loops, result writing and analysis programs under `scripts/<topic>/`, with user-facing entry points directly under `scripts/`. Put publication compositions and figure-specific helpers in `paper/figure_code/`. Shared scientific functions belong in the library, not in scripts imported by other scripts. The library must not import study scripts, parse command-line arguments or start study-wide analyses on import.
