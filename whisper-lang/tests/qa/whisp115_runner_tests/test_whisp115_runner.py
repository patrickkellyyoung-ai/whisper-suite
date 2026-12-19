"""Isolated unittest entrypoint for the WHISP-115 release-gate workflow."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

TESTS = Path(__file__).resolve().parents[2]
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

from test_whisp_115_wave1_gate import test_all_ten_no_ide_release_steps


class TestWave1StandaloneGate(unittest.TestCase):
    def test_ten_step_cli_to_native_executable_flow(self):
        test_all_ten_no_ide_release_steps()
