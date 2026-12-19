"""Tests for apex/multimodal/global_hotkey.py (APEX2-106-R2).

Parsing tests are pure. The registration tests use a rare test-only combination
(ctrl+alt+shift+f23) so they never touch the real Ctrl+Alt+A on this machine.
Run:  python -I apex\\multimodal\\test_global_hotkey.py   (prints APEX2-106-R2 PASS)
"""

from __future__ import annotations

import ctypes
import sys
import threading
import time
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from apex.multimodal import global_hotkey as gh  # noqa: E402

TEST_COMBO = "ctrl+alt+shift+f23"
IS_WINDOWS = sys.platform == "win32"


class ParseTests(unittest.TestCase):
    def test_default_is_ctrl_alt_a(self):
        mods, vk = gh.parse_hotkey(gh.DEFAULT_HOTKEY)
        self.assertEqual(mods, gh.MOD_CONTROL | gh.MOD_ALT)
        self.assertEqual(vk, ord("A"))

    def test_case_and_spacing_are_normalised(self):
        self.assertEqual(gh.parse_hotkey(" Ctrl + Alt + a "), gh.parse_hotkey("ctrl+alt+a"))

    def test_control_alias_and_shift_and_win(self):
        mods, _ = gh.parse_hotkey("control+shift+win+7")
        self.assertEqual(mods, gh.MOD_CONTROL | gh.MOD_SHIFT | gh.MOD_WIN)

    def test_function_keys_map_to_vk_f1_base(self):
        self.assertEqual(gh.parse_hotkey("ctrl+f1")[1], 0x70)
        self.assertEqual(gh.parse_hotkey("ctrl+f12")[1], 0x7B)
        self.assertEqual(gh.parse_hotkey("ctrl+f24")[1], 0x87)

    def test_digits_use_ascii_virtual_keys(self):
        self.assertEqual(gh.parse_hotkey("alt+5")[1], ord("5"))

    def test_rejections(self):
        bad = [
            "", "   ", None, "a",               # no modifier, or empty
            "ctrl+", "+a",                       # empty parts
            "hyper+a",                           # unknown modifier
            "ctrl+ctrl+a",                       # duplicate modifier
            "ctrl+alt+ab",                       # multi-char key
            "ctrl+f25",                          # out of range function key
            "ctrl+!",                            # unsupported symbol
        ]
        for spec in bad:
            with self.assertRaises(gh.HotkeyError, msg=repr(spec)):
                gh.parse_hotkey(spec)


@unittest.skipUnless(IS_WINDOWS, "RegisterHotKey is Windows-only")
class RegistrationTests(unittest.TestCase):
    def test_summon_callback_runs_when_hotkey_message_arrives(self):
        fired = threading.Event()
        launcher = gh.HotkeyLauncher(fired.set, TEST_COMBO)
        launcher.start()
        try:
            self.assertTrue(launcher.post_test_press())
            self.assertTrue(fired.wait(3.0), "callback did not fire")
            self.assertEqual(launcher.fired, 1)
        finally:
            launcher.stop()

    def test_each_press_fires_once_and_order_is_kept(self):
        seen = []
        launcher = gh.HotkeyLauncher(lambda: seen.append(time.monotonic()), TEST_COMBO)
        launcher.start()
        try:
            for _ in range(3):
                launcher.post_test_press()
            deadline = time.monotonic() + 3.0
            while len(seen) < 3 and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(len(seen), 3)
            self.assertEqual(seen, sorted(seen))
        finally:
            launcher.stop()

    def test_broken_callback_does_not_kill_listener(self):
        calls = {"n": 0}

        def broken():
            calls["n"] += 1
            raise RuntimeError("ui not ready")

        launcher = gh.HotkeyLauncher(broken, TEST_COMBO)
        launcher.start()
        try:
            launcher.post_test_press()
            launcher.post_test_press()
            deadline = time.monotonic() + 3.0
            while calls["n"] < 2 and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(calls["n"], 2)
        finally:
            launcher.stop()

    def test_stop_releases_the_combination_for_reuse(self):
        first = gh.HotkeyLauncher(lambda: None, TEST_COMBO)
        first.start()
        first.stop()
        second = gh.HotkeyLauncher(lambda: None, TEST_COMBO)
        second.start()  # would raise if the first registration were still held
        second.stop()

    def test_conflicting_registration_is_reported_not_swallowed(self):
        holder = gh.HotkeyLauncher(lambda: None, TEST_COMBO)
        holder.start()
        try:
            clash = gh.HotkeyLauncher(lambda: None, TEST_COMBO)
            with self.assertRaises(gh.HotkeyError) as ctx:
                clash.start()
            self.assertIn("RegisterHotKey failed", str(ctx.exception))
        finally:
            holder.stop()

    def test_start_twice_is_rejected(self):
        launcher = gh.HotkeyLauncher(lambda: None, TEST_COMBO)
        launcher.start()
        try:
            with self.assertRaises(gh.HotkeyError):
                launcher.start()
        finally:
            launcher.stop()

    def test_post_press_requires_running_launcher(self):
        launcher = gh.HotkeyLauncher(lambda: None, TEST_COMBO)
        with self.assertRaises(gh.HotkeyError):
            launcher.post_test_press()

    def test_stop_before_start_is_a_no_op(self):
        gh.HotkeyLauncher(lambda: None, TEST_COMBO).stop()


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("APEX2-106-R2 PASS")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
