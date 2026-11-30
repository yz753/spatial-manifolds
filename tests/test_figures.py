import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import pymupdf
from spatial_manifolds.plotting.export import export_panels, validate_rect

ROOT = Path(__file__).resolve().parents[1]


class PanelTests(unittest.TestCase):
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
        m = json.loads((ROOT / "paper/figure_manifest.json").read_text())
        self.assertEqual(len({s["output"] for s in m.values()}), len(m))
        for spec in m.values():
            self.assertTrue((ROOT / spec["script"]).is_file())
            for prerequisite in spec.get("prerequisites", []) + spec.get("fresh_prerequisites", []):
                self.assertTrue((ROOT / prerequisite).is_file(), prerequisite)
            self.assertEqual(len(spec["reference_page_size_points"]), 2)
            self.assertTrue(all(x > 0 for x in spec["reference_page_size_points"]))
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
