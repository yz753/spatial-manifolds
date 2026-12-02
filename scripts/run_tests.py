#!/usr/bin/env python3
"""Run fast scientific and command checks without recordings or DataStore."""

import unittest
import sys
from _bootstrap import ROOT

if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "tests"))
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    )
    raise SystemExit(0 if result.wasSuccessful() else 1)
