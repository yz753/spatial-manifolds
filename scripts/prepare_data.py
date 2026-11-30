#!/usr/bin/env python3
"""Prepare archived analysis inputs for redrawing the paper figures."""

import argparse
from pathlib import Path
from _bootstrap import add_options, configure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--source", type=Path, help="Original local checkout to read")
    sources.add_argument("--download", action="store_true", help="Download the archived revision from GitHub")
    args = parser.parse_args()
    configure(args)
    from spatial_manifolds.common import paths
    from _reference import import_reference, prepare

    if paths.DATA_ROOT.exists() and any(paths.DATA_ROOT.iterdir()):
        raise RuntimeError("This run already has analysis inputs. Use it as-is or choose a new --run.")
    if args.source or args.download:
        import_reference(args.source)
    prepare()
    print(f"Archived analysis inputs ready: {paths.DATA_ROOT}")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
