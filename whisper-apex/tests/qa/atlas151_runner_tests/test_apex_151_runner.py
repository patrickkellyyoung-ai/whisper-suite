"""Unittest runner wrapper for the APEX-151 live coding integration flow."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

QA_DIR = Path(__file__).resolve().parents[1]
if str(QA_DIR) not in sys.path:
    sys.path.insert(0, str(QA_DIR))

from test_apex_151_atlas_e2e import exercise_atlas_to_patch_flow


class TestAtlas151Runner(unittest.TestCase):
    def test_local_atlas_response_drives_corrected_code(self):
        evidence = exercise_atlas_to_patch_flow()
        self.assertEqual(evidence["baseline"], 9)
        self.assertEqual(evidence["patched"], 10)
        self.assertEqual(evidence["target"], "src/calculator.py")
