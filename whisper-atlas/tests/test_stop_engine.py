"""Real executable tests for the ATLAS-151 stop-condition engine.

Covers the acceptance criteria: multi-token stop strings (no leak of the stop
string into output) and mid-stream cancellation, plus EOS, max-token, and
mid-token stop-string truncation.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from atlas.sampling.stop import StopController, StopError, StopReason

TOKEN = "ATLAS_151_OK"


class StopEngineTest(unittest.TestCase):
    def test_multi_token_stop_string_not_leaked(self):
        c = StopController(stop_strings=["END"])
        out = []
        for tok_id, tok_text in ((1, "E"), (2, "N"), (3, "D")):
            d = c.step(tok_id, tok_text)
            out.append(d.emit)
            if d.should_stop:
                break
        self.assertEqual(c.reason, StopReason.STOP_STRING)
        self.assertEqual(c.matched_stop, "END")
        self.assertEqual("".join(out), "EN")
        self.assertEqual(c.emitted_text, "EN")

    def test_mid_stream_cancellation(self):
        flag = {"cancelled": False}
        c = StopController(cancel=lambda: flag["cancelled"])
        d = c.step(1, "hello")
        self.assertFalse(d.should_stop)
        flag["cancelled"] = True
        d = c.step(2, " world")
        self.assertTrue(d.should_stop)
        self.assertEqual(d.reason, StopReason.CANCELLED)
        self.assertEqual(d.emit, "")

    def test_eos_token_stops_without_emitting(self):
        c = StopController(eos_token_id=7)
        d = c.step(7, "<eos>")
        self.assertTrue(d.should_stop)
        self.assertEqual(d.reason, StopReason.EOS)
        self.assertEqual(d.emit, "")

    def test_max_tokens_cap(self):
        c = StopController(max_tokens=2)
        self.assertFalse(c.step(1, "a").should_stop)
        self.assertFalse(c.step(2, "b").should_stop)
        d = c.step(3, "c")
        self.assertTrue(d.should_stop)
        self.assertEqual(d.reason, StopReason.MAX_TOKENS)
        self.assertEqual(d.emit, "")

    def test_stop_string_mid_token_truncated(self):
        c = StopController(stop_strings=["END"])
        d = c.step(1, "helloENDX")
        self.assertTrue(d.should_stop)
        self.assertEqual(d.reason, StopReason.STOP_STRING)
        self.assertEqual(d.emit, "hello")

    def test_stepping_stopped_controller_raises(self):
        c = StopController(stop_strings=["STOP"])
        c.step(1, "STOP")
        with self.assertRaises(StopError):
            c.step(2, "x")

    def test_invalid_max_tokens(self):
        with self.assertRaises(StopError):
            StopController(max_tokens=0)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(StopEngineTest)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful():
        print(TOKEN)
    sys.exit(0 if result.wasSuccessful() else 1)
