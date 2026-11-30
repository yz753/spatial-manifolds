#!/usr/bin/env python3
"""Generate full figures, individual panels, or both using the same composition."""

import argparse
import json
import shutil
from pathlib import Path
from _bootstrap import add_options, configure


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    add_options(p)
    p.add_argument("--figure", required=True, help="Figure ID (fig06, figs01, ...) or all")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--full", action="store_true", help="Export the complete figure (default)")
    modes.add_argument(
        "--panel", nargs="*", metavar="LETTER", help="Only panels; omit letters for all panels"
    )
    modes.add_argument("--both", action="store_true", help="Export complete figure and all its panels")
    p.add_argument(
        "--from-reference",
        action="store_true",
        help="Explicitly export frozen upstream PDFs; do not recalculate",
    )
    p.add_argument("--list", action="store_true", help="List figures and panels without building")
    return p


def generate(args):
    configure(args)
    from spatial_manifolds.common import paths
    from _execution import execute_script
    from _reference import stage_assets, figure_reference
    from spatial_manifolds.plotting.export import export_panels

    registry = json.loads((paths.REPO_ROOT / "paper/figure_manifest.json").read_text())
    if args.list:
        for ident, spec in registry.items():
            print(
                f"{ident}: {spec['label']} | panels {', '.join(spec['panels']) or '(unlettered)'} | {spec['title']}"
            )
        return
    names = list(registry) if args.figure == "all" else [args.figure.lower()]
    unknown = set(names) - set(registry)
    if unknown:
        raise RuntimeError(f"Unknown figures: {sorted(unknown)}")
    if not args.from_reference:
        if not paths.DATA_ROOT.is_dir():
            raise FileNotFoundError("Prepare analysis inputs first: python scripts/prepare_data.py")
        stage_assets()
    outputs = []
    for ident in names:
        spec = registry[ident]
        want_full = args.panel is None
        want_panels = args.panel is not None or args.both
        if want_panels and not spec["panels"]:
            if args.both:
                want_panels = False  # Unlettered sheets have no separate panels.
            else:
                raise RuntimeError(f"{ident} has no lettered panels; use --full.")
        selected = args.panel or None
        if selected:
            selected = [x.upper() for x in selected]
            if set(selected) - set(spec["panels"]):
                raise RuntimeError(f"{ident}: available panels are {list(spec['panels'])}")
        if args.from_reference:
            source = figure_reference(spec)
        else:
            for key in spec["requires"]:
                root = {"nwb": paths.NWB_ROOT, "lfp": paths.LFP_ROOT, "atlas": paths.ATLAS_ROOT}[key]
                if not root.is_dir():
                    raise RuntimeError(
                        f"{ident}: required {key} data are unavailable at {root}. Configure the input path, or explicitly use --from-reference."
                    )
            for relative in spec.get("required_derived_inputs", []):
                if not (paths.DATA_ROOT / relative).is_file():
                    raise RuntimeError(
                        f"{ident}: missing derived input {relative}; regenerate it from recordings before redrawing."
                    )
            source = paths.WORK_ROOT / spec["output"]
            # Remove prior exports before running, so a failure cannot leave an
            # old figure looking like the new result.
            source.unlink(missing_ok=True)
            if want_full:
                (paths.RUN_ROOT / "figures" / spec["group"] / f"{ident}.pdf").unlink(missing_ok=True)
            if want_panels:
                for label in selected or spec["panels"]:
                    (paths.RUN_ROOT / "figures/panels" / ident / f"{ident}_{label}.pdf").unlink(
                        missing_ok=True
                    )
            prerequisites = list(spec.get("prerequisites", []))
            origin = paths.RUN_ROOT / "input_source.txt"
            if origin.exists() and origin.read_text().splitlines()[0] == "recordings":
                prerequisites += spec.get("fresh_prerequisites", [])
            for prerequisite in prerequisites:
                execute_script(paths.REPO_ROOT / prerequisite, log_name=ident + "-" + Path(prerequisite).stem)
            execute_script(paths.REPO_ROOT / spec["script"], spec.get("args", []), ident)
            if not source.is_file():
                raise RuntimeError(f"{ident}: drawing program did not create {source}")
        # Reference exports are kept distinct from newly rendered figures.
        root = paths.RUN_ROOT / ("reference_exports" if args.from_reference else "figures")
        produced = []
        if want_full:
            dest = root / spec["group"] / f"{ident}.pdf"
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest)
            produced.append(dest)
        if want_panels:
            import pymupdf

            with pymupdf.open(source) as document:
                actual = [document[0].rect.width, document[0].rect.height]
            expected = spec["reference_page_size_points"]
            if any(abs(a - b) / b > 0.025 for a, b in zip(actual, expected)):
                raise RuntimeError(
                    f"{ident}: page layout changed; review panel rectangles before exporting panels."
                )
            produced.extend(export_panels(source, root / "panels" / ident, ident, spec["panels"], selected))
        outputs.extend(produced)
    for output in outputs:
        print(output)


def main():
    args = parser().parse_args()
    try:
        generate(args)
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
