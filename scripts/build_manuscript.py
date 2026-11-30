#!/usr/bin/env python3
"""Compile manuscript source with a complete, explicitly selected figure set."""

import argparse
import json
import shutil
from _bootstrap import add_options, configure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    parser.add_argument("--format", choices=["cell", "nature", "docx", "extra"], default="cell")
    parser.add_argument(
        "--from-reference", action="store_true", help="Use the frozen reference figure set explicitly"
    )
    args = parser.parse_args()
    configure(args)
    from spatial_manifolds.common import paths
    from _reference import stage_manuscript_sources, figure_reference
    from _execution import execute_script

    stage_manuscript_sources()
    registry = json.loads((paths.REPO_ROOT / "paper/figure_manifest.json").read_text())
    for ident, spec in registry.items():
        if (spec["group"] == "extra") != (args.format == "extra"):
            continue
        source = (
            figure_reference(spec)
            if args.from_reference
            else paths.RUN_ROOT / "figures" / spec["group"] / f"{ident}.pdf"
        )
        if not source.is_file():
            raise RuntimeError(
                f"Missing {ident}: {source}. Build the complete figure set first, or explicitly select --from-reference."
            )
        shutil.copy2(source, paths.WORK_ROOT / spec["output"])
    builders = {
        "cell": ("build_cell_pdf.py", "AnchorDynamics2026_Cell_mockup.pdf"),
        "nature": ("build_nature_pdf.py", "AnchorDynamics2026_Nature_mockup.pdf"),
        "docx": ("build_docx.py", "google_doc/AnchorDynamics2026_manuscript.docx"),
        "extra": ("build_extra_pdf.py", "AnchorDynamics2026_Extra_analyses.pdf"),
    }
    script, output = builders[args.format]
    source = paths.WORK_ROOT / output
    source.unlink(missing_ok=True)
    execute_script(paths.REPO_ROOT / "paper/build" / script)
    if not source.is_file():
        raise RuntimeError(f"Manuscript builder did not produce {output}")
    destination = (
        paths.RUN_ROOT / "manuscript" / (("reference_" if args.from_reference else "") + source.name)
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    print(destination)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc
