#!/usr/bin/env python3
"""Compile manuscript source with a complete, explicitly selected figure set."""


import argparse
import json
import shutil
from _bootstrap import add_options, configure
from spatial_manifolds.common.config import file_path as _configured_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    parser.add_argument("--format", choices=["cell", "nature", "docx", "extra"], default="cell")
    args = parser.parse_args()
    configure(args)
    from spatial_manifolds.common import paths
    from _assets import stage_manuscript_sources
    from _execution import execute_script

    stage_manuscript_sources()
    registry = json.loads((paths.REPO_ROOT / _configured_file('configs_figures_json')).read_text())
    for ident, spec in registry.items():
        if (spec["group"] == "extra") != (args.format == "extra"):
            continue
        source = paths.FIGURES_ROOT / spec["group"] / _configured_file("ident_pdf", ident=ident)
        if not source.is_file():
            raise RuntimeError(
                f"Missing {ident}: {source}. Build the complete figure set first."
            )
        shutil.copy2(source, paths.WORK_ROOT / spec["output"])
    builders = {
        "cell": ("build_cell_pdf.py", _configured_file("anchordynamics2026_cell_mockup_pdf")),
        "nature": ("build_nature_pdf.py", _configured_file("anchordynamics2026_nature_mockup_pdf")),
        "docx": ("build_docx.py", _configured_file('google_doc_anchordynamics2026_manuscript_docx')),
        "extra": ("build_extra_pdf.py", _configured_file("anchordynamics2026_extra_analyses_pdf")),
    }
    script, output = builders[args.format]
    source = paths.WORK_ROOT / output
    source.unlink(missing_ok=True)
    execute_script(paths.REPO_ROOT / "scripts/manuscript" / script)
    if not source.is_file():
        raise RuntimeError(f"Manuscript builder did not produce {output}")
    destination = paths.MANUSCRIPT_ROOT / source.name
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    print(destination)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc
