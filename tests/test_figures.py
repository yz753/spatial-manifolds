import json
import contextlib
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from contextlib import ExitStack
import pymupdf
from spatial_manifolds.plotting.export import export_panels, validate_rect

ROOT = Path(__file__).resolve().parents[1]


class PanelTests(unittest.TestCase):
    def test_paper_and_extra_selections_partition_the_registry(self):
        from generate_figures import select_figures

        registry = json.loads((ROOT / "configs/figures.json").read_text())
        paper = select_figures(registry, "paper")
        extra = select_figures(registry, "extra")
        self.assertEqual(paper, [k for k, v in registry.items() if v["group"] in ("main", "supplementary")])
        self.assertEqual(extra, [k for k, v in registry.items() if v["group"] == "extra"])
        self.assertFalse(set(paper) & set(extra))
        self.assertEqual(set(paper + extra), set(select_figures(registry, "all")))
        self.assertEqual(select_figures(registry, "FIG06"), ["fig06"])
        with self.assertRaisesRegex(RuntimeError, "Unknown figure"):
            select_figures(registry, "unknown")

    def test_group_builds_only_its_figures_and_checks_only_their_inputs(self):
        import generate_figures
        import _execution
        from spatial_manifolds.common import paths

        for selection, expected in (("paper", ["fig01", "figs01"]), ("extra", ["fige01"]),
                                    ("all", ["fig01", "figs01", "fige01"])):
            with self.subTest(selection=selection), tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
                root = Path(folder)
                (root / "configs").mkdir()
                (root / "analysis").mkdir()
                (root / "work").mkdir()
                registry = {
                    ident: dict(label=ident, title=ident, script=f"{ident}.py", args=[],
                                output=f"{ident}.pdf", group=group, requires=[], panels={})
                    for ident, group in (("fig01", "main"), ("figs01", "supplementary"), ("fige01", "extra"))
                }
                for ident in set(registry) - set(expected):
                    registry[ident]["required_derived_inputs"] = ["not_computed.csv"]
                (root / "configs/figures.json").write_text(json.dumps(registry))
                for name, value in {"REPO_ROOT": root, "DATA_ROOT": root / "analysis",
                                    "WORK_ROOT": root / "work", "FIGURES_ROOT": root / "figures"}.items():
                    stack.enter_context(patch.object(paths, name, value))
                assets = stack.enter_context(patch("_assets.stage_assets"))
                calls = []
                def draw(script, *args, **kwargs):
                    calls.append(script.stem)
                    (root / "work" / f"{script.stem}.pdf").write_bytes(b"figure")
                stack.enter_context(patch.object(_execution, "execute_script", side_effect=draw))
                generate_figures.generate(generate_figures.parser().parse_args(["--figure", selection, "--both"]))
                self.assertEqual(calls, expected)
                self.assertEqual({p.stem for p in (root / "figures").rglob("*.pdf")}, set(expected))
                assets.assert_called_once()

                calls.clear()
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    generate_figures.generate(generate_figures.parser().parse_args(["--figure", selection, "--list"]))
                self.assertEqual([line.split(':')[0] for line in output.getvalue().splitlines()], expected)
                self.assertEqual(calls, [])

    def test_figures_use_paper_output_directory(self):
        import generate_figures
        import _execution
        from spatial_manifolds.common import paths

        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            root = Path(folder)
            (root / "configs").mkdir()
            (root / "analysis").mkdir()
            (root / "work").mkdir()
            registry = {"fig01": {
                "script": "draw.py", "args": [], "output": "full.pdf", "group": "main",
                "requires": [], "panels": {}, "prerequisites": ["calculate.py"],
            }}
            (root / "configs/figures.json").write_text(json.dumps(registry))
            for name, value in {"REPO_ROOT": root, "DATA_ROOT": root / "analysis",
                                "WORK_ROOT": root / "work", "FIGURES_ROOT": root / "paper/figures"}.items():
                stack.enter_context(patch.object(paths, name, value))
            stack.enter_context(patch("_assets.stage_assets"))
            calls = []
            def execute(script, *args, **kwargs):
                calls.append(script.name)
                if script.name == "draw.py":
                    (root / "work/full.pdf").write_bytes(b"newly generated figure")
            stack.enter_context(patch.object(_execution, "execute_script", side_effect=execute))
            generate_figures.generate(generate_figures.parser().parse_args(["--figure", "fig01"]))
            self.assertEqual(calls, ["calculate.py", "draw.py"])
            self.assertEqual((root / "paper/figures/main/fig01.pdf").read_bytes(), b"newly generated figure")

            registry["fig01"]["required_derived_inputs"] = ["missing.csv"]
            (root / "configs/figures.json").write_text(json.dumps(registry))
            calls.clear()
            with self.assertRaisesRegex(RuntimeError, "missing derived input"):
                generate_figures.generate(generate_figures.parser().parse_args(["--figure", "fig01"]))
            self.assertEqual(calls, [])

    def test_crops_preserve_visible_panels_and_vector_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "full.pdf"
            with pymupdf.open() as d:
                p = d.new_page(width=200, height=100)
                p.insert_text((10, 30), "Panel A")
                p.insert_text((110, 30), "Panel B")
                d.save(source)
            outputs = export_panels(
                source, root / "panels", "fig01", {"A": [0, 0, 0.5, 1], "B": [0.5, 0, 1, 1]}, ["B"]
            )
            self.assertEqual(len(outputs), 1)
            with pymupdf.open(outputs[0]) as d:
                self.assertAlmostEqual(d[0].rect.width, 100)
                self.assertIn("Panel B", d[0].get_text())
                self.assertNotIn("Panel A", d[0].get_text())

    def test_invalid_rectangles_fail(self):
        for rect in ([0, 0, 0, 1], [-0.1, 0, 1, 1], [0, 0, 1, 1.1]):
            with self.assertRaises(ValueError):
                validate_rect(rect)

    def test_unknown_panel_does_not_export(self):
        with self.assertRaises(ValueError):
            export_panels("unused.pdf", "unused", "fig01", {"A": [0, 0, 1, 1]}, ["Z"])

    def test_registry_unique_outputs_and_valid_rectangles(self):
        m = json.loads((ROOT / "configs/figures.json").read_text())
        self.assertEqual(len({s["output"] for s in m.values()}), len(m))
        for spec in m.values():
            self.assertTrue((ROOT / spec["script"]).is_file())
            for prerequisite in spec.get("prerequisites", []):
                self.assertTrue((ROOT / prerequisite).is_file(), prerequisite)
            self.assertEqual(len(spec["page_size_points"]), 2)
            self.assertTrue(all(x > 0 for x in spec["page_size_points"]))
            for panel in spec["panels"].values():
                validate_rect(panel["rect"] if isinstance(panel, dict) else panel)
                if isinstance(panel, dict):
                    for mask in panel.get("exclude", []):
                        validate_rect(mask)

    def test_mutually_exclusive_cli_modes(self):
        p = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/generate_figures.py"),
                "--figure",
                "fig06",
                "--full",
                "--both",
            ],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("not allowed with", p.stderr)
