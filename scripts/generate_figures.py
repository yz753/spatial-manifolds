#!/usr/bin/env python3
"""Generate full figures, individual panels, or both using the same composition."""


import argparse
import json
import shutil
from pathlib import Path
from _bootstrap import add_options, configure
from spatial_manifolds.common.config import file_path as _configured_file


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    add_options(p)
    p.add_argument("--figure", required=True, help="Figure ID (fig06, figs01, ...), paper, extra or all")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--full", action="store_true", help="Export the complete figure (default)")
    modes.add_argument(
        "--panel", nargs="*", metavar="LETTER", help="Only panels; omit letters for all panels"
    )
    modes.add_argument("--both", action="store_true", help="Export complete figure and all its panels")
    p.add_argument("--list", action="store_true", help="List figures and panels without building")
    return p


def select_figures(registry, selection):
    """Select figures in registry order; paper includes main and supplementary."""
    selection = selection.lower()
    if selection == "all":
        return list(registry)
    if selection in ("paper", "extra"):
        groups = ("main", "supplementary") if selection == "paper" else ("extra",)
        return [ident for ident, spec in registry.items() if spec["group"] in groups]
    if selection not in registry:
        raise RuntimeError(f"Unknown figure: {selection}")
    return [selection]


def generate(args):
    configure(args)
    from spatial_manifolds.common import paths
    from _execution import execute_script
    from _assets import stage_assets
    from spatial_manifolds.plotting.export import export_panels

    registry = json.loads((paths.REPO_ROOT / _configured_file('configs_figures_json')).read_text())
    names = select_figures(registry, args.figure)
    if args.list:
        for ident in names:
            spec = registry[ident]
            print(
                f"{ident}: {spec['label']} | panels {', '.join(spec['panels']) or '(unlettered)'} | {spec['title']}"
            )
        return
    if not paths.DATA_ROOT.is_dir():
        raise FileNotFoundError("Missing analysis outputs. Select the required analyses with scripts/run_analysis.py --list.")
    # Check declared inputs for the whole selection before starting expensive drawings.
    roots = {"nwb": paths.NWB_ROOT, "lfp": paths.LFP_ROOT,
             "atlas": paths.ATLAS_ROOT, "histology": paths.HISTOLOGY_ROOT}
    missing = []
    for ident in names:
        spec = registry[ident]
        for key in spec["requires"]:
            if not roots[key].is_dir():
                missing.append(f"{ident}: required {key} directory: {roots[key]}")
        for key, filenames in spec.get("required_external_inputs", {}).items():
            for filename in filenames:
                if not (roots[key] / filename).is_file():
                    missing.append(f"{ident}: experimental input: {roots[key] / filename}")
        for relative in spec.get("required_derived_inputs", []):
            if not (paths.DATA_ROOT / relative).is_file():
                missing.append(f"{ident}: missing derived input {relative}")
    if missing:
        raise RuntimeError("\n".join(missing) + "\nSee README for input configuration and known reproduction gaps.")
    from run_statistics import check_statistics
    check_statistics(registry, names)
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
        source = paths.WORK_ROOT / spec["output"]
        # Remove prior exports before running, so a failure cannot leave an
        # old figure looking like the new result.
        source.unlink(missing_ok=True)
        if want_full:
            (paths.FIGURES_ROOT / spec["group"] / _configured_file("ident_pdf", ident=ident)).unlink(missing_ok=True)
        if want_panels:
            for label in selected or spec["panels"]:
                (paths.FIGURES_ROOT / "panels" / ident / _configured_file("ident_label_pdf", ident=ident, label=label)).unlink(
                    missing_ok=True
                )
        prerequisites = spec.get("prerequisites", [])
        for prerequisite in prerequisites:
            execute_script(paths.REPO_ROOT / prerequisite, log_name=ident + "-" + Path(prerequisite).stem)
        execute_script(paths.REPO_ROOT / spec["script"], spec.get("args", []), ident)
        if not source.is_file():
            raise RuntimeError(f"{ident}: drawing program did not create {source}")
        root = paths.FIGURES_ROOT
        produced = []
        if want_full:
            dest = root / spec["group"] / _configured_file("ident_pdf", ident=ident)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest)
            produced.append(dest)
        if want_panels:
            import pymupdf

            with pymupdf.open(source) as document:
                actual = [document[0].rect.width, document[0].rect.height]
            expected = spec["page_size_points"]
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
