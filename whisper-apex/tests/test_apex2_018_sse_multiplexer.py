"""APEX2-018 acceptance: per-persona streaming SSE multiplexer with speaker tags."""
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from apex.personas_v2.sse_multiplexer import (
    SSEEvent, SSEMultiplexer, SSEMultiplexerError, TOKEN, parse_sse,
)


class SSEMultiplexerTests(unittest.TestCase):
    def make_mux(self):
        mux = SSEMultiplexer()
        mux.add_persona("ada", "Ada")
        mux.add_persona("rex", "Rex")
        mux.add_persona("tess")
        return mux

    def test_register_and_duplicate_persona(self):
        mux = self.make_mux()
        people = {p["persona_id"]: p for p in mux.personas()}
        self.assertEqual(people["ada"]["display_name"], "Ada")
        self.assertEqual(people["tess"]["display_name"], "tess")  # defaults to id
        self.assertFalse(people["ada"]["active"])
        with self.assertRaises(SSEMultiplexerError):
            mux.add_persona("ada", "Again")
        with self.assertRaises(SSEMultiplexerError):
            mux.add_persona("   ")

    def test_register_cast_from_dicts_and_objects(self):
        class P:
            def __init__(self, pid, name):
                self.persona_id = pid
                self.display_name = name

        mux = SSEMultiplexer()
        mux.register_cast([{"persona_id": "a", "display_name": "Alpha"}, P("b", "Beta")])
        ids = {p["persona_id"] for p in mux.personas()}
        self.assertEqual(ids, {"a", "b"})

    def test_begin_push_finish_lifecycle_and_tags(self):
        mux = self.make_mux()
        start = mux.begin("ada", message_id="m1")
        self.assertEqual(start.event, "speaker_start")
        self.assertEqual(start.data["speaker_id"], "ada")
        self.assertEqual(start.data["speaker_name"], "Ada")
        self.assertEqual(start.data["message_id"], "m1")
        self.assertIn("ada", mux.active_streams())

        delta = mux.push("ada", "Hello ")
        self.assertEqual(delta.event, "delta")
        self.assertEqual(delta.data["text"], "Hello ")
        self.assertEqual(delta.data["speaker_id"], "ada")

        end = mux.finish("ada")
        self.assertEqual(end.event, "speaker_end")
        self.assertTrue(end.data["complete"])
        self.assertEqual(mux.active_streams(), [])

    def test_push_auto_begin_and_finish_with_final_text(self):
        mux = self.make_mux()
        ev = mux.push("rex", "x")
        events = mux.drain()
        self.assertEqual(events[0].event, "speaker_start")
        self.assertEqual(events[1].event, "delta")
        self.assertEqual(ev.seq, events[1].seq)

        end = mux.finish("rex", final_text=" done")
        drained = mux.drain()
        self.assertEqual([e.event for e in drained], ["delta", "speaker_end"])
        self.assertEqual(drained[0].data["text"], " done")
        self.assertEqual(end.event, "speaker_end")

    def test_interleaved_push_preserves_speaker_separation(self):
        mux = self.make_mux()
        mux.push("ada", "SQLite ")
        mux.push("rex", "I prefer ")
        mux.push("ada", "schema.")
        mux.push("rex", "Postgres.")
        mux.push("tess", "Tests ready.")
        for pid in ("ada", "rex", "tess"):
            mux.finish(pid)
        text = mux.drain_sse()
        parsed = parse_sse(text)
        by_speaker = {}
        for p in parsed:
            if p["event"] == "delta":
                by_speaker[p["data"]["speaker_id"]] = by_speaker.get(
                    p["data"]["speaker_id"], "") + p["data"]["text"]
        self.assertEqual(by_speaker, {
            "ada": "SQLite schema.",
            "rex": "I prefer Postgres.",
            "tess": "Tests ready.",
        })
        names = {p["data"]["speaker_id"]: p["data"]["speaker_name"]
                 for p in parsed if "speaker_id" in p["data"]}
        self.assertEqual(names["ada"], "Ada")
        self.assertEqual(names["rex"], "Rex")

    def test_sequence_ids_strictly_increase(self):
        mux = self.make_mux()
        mux.push("ada", "a")
        mux.push("rex", "b")
        mux.heartbeat()
        mux.push("tess", "c")
        events = mux.drain()
        seqs = [e.seq for e in events]
        self.assertEqual(seqs, sorted(seqs))
        self.assertEqual(len(set(seqs)), len(seqs))
        self.assertEqual(events[-1].seq, mux.stats()["seq"])

    def test_sse_wire_format_roundtrip(self):
        mux = self.make_mux()
        mux.begin("ada", message_id="msg-7")
        mux.push("ada", "line1\nline2")
        mux.finish("ada")
        text = mux.drain_sse()
        self.assertIn("event: speaker_start\n", text)
        self.assertIn("event: delta\n", text)
        self.assertIn("event: speaker_end\n", text)
        self.assertTrue(text.endswith("\n\n"))
        parsed = parse_sse(text)
        self.assertEqual(parsed[0]["event"], "speaker_start")
        self.assertEqual(parsed[1]["data"]["text"], "line1\nline2")
        self.assertEqual(parsed[1]["data"]["speaker_id"], "ada")
        self.assertEqual(parsed[1]["id"], str(parsed[1]["data"]["seq"]))

    def test_unicode_and_empty_delta_allowed(self):
        mux = self.make_mux()
        mux.push("ada", "你好 👋 ")
        mux.push("ada", "")
        mux.push("ada", "ok")
        text = mux.drain_sse()
        parsed = parse_sse(text)
        deltas = [p["data"]["text"] for p in parsed if p["event"] == "delta"]
        self.assertEqual(deltas, ["你好 👋 ", "", "ok"])
        self.assertEqual(mux.stats()["personas"]["ada"]["chars"], len("你好 👋 ok"))

    def test_error_and_cancel_emit_speaker_error(self):
        mux = self.make_mux()
        mux.begin("ada")
        err = mux.finish("ada", error="model timeout")
        self.assertEqual(err.event, "speaker_error")
        self.assertIn("timeout", err.data["error"])
        self.assertEqual(err.data["speaker_id"], "ada")
        self.assertEqual(mux.active_streams(), [])

        mux.begin("rex")
        cancelled = mux.cancel("rex", "user stopped")
        self.assertEqual(cancelled.event, "speaker_error")
        self.assertEqual(cancelled.data["error"], "user stopped")

    def test_interleave_round_robin_fairness(self):
        mux = self.make_mux()
        streams = {
            "ada": iter(["A1", "A2", "A3"]),
            "rex": iter(["B1"]),
            "tess": iter(["C1", "C2"]),
        }
        frames = list(mux.interleave(streams))
        parsed = parse_sse("".join(frames))
        deltas = [(p["data"]["speaker_id"], p["data"]["text"])
                  for p in parsed if p["event"] == "delta"]
        self.assertEqual(deltas, [
            ("ada", "A1"), ("rex", "B1"), ("tess", "C1"),
            ("ada", "A2"), ("tess", "C2"), ("ada", "A3"),
        ])
        # every persona has exactly one start and one end event
        starts = [p["data"]["speaker_id"] for p in parsed if p["event"] == "speaker_start"]
        ends = [p["data"]["speaker_id"] for p in parsed if p["event"] == "speaker_end"]
        self.assertEqual(sorted(starts), ["ada", "rex", "tess"])
        self.assertEqual(sorted(ends), ["ada", "rex", "tess"])
        self.assertEqual(mux.active_streams(), [])
        self.assertEqual(mux.stats()["pending"], 0)

    def test_interleave_stream_exception_emits_error_and_continues(self):
        mux = self.make_mux()

        def broken():
            yield "partial"
            raise RuntimeError("boom")

        parsed = parse_sse("".join(mux.interleave({"ada": broken(), "rex": iter(["ok"])})))
        errors = [p for p in parsed if p["event"] == "speaker_error"]
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]["data"]["speaker_id"], "ada")
        self.assertIn("boom", errors[0]["data"]["error"])
        rex_deltas = [p["data"]["text"] for p in parsed
                      if p["event"] == "delta" and p["data"]["speaker_id"] == "rex"]
        self.assertEqual(rex_deltas, ["ok"])
        self.assertEqual(mux.active_streams(), [])

    def test_interleave_heartbeats_and_validation(self):
        mux = self.make_mux()
        frames = "".join(mux.interleave({"ada": iter(["a", "b"])}, include_heartbeats_every=1))
        parsed = parse_sse(frames)
        self.assertEqual(sum(1 for p in parsed if p["event"] == "heartbeat"), 2)
        with self.assertRaises(SSEMultiplexerError):
            list(mux.interleave({}))
        with self.assertRaises(SSEMultiplexerError):
            list(mux.interleave({"ghost": iter(["x"])}))

    def test_thread_safe_concurrent_pushes(self):
        mux = self.make_mux()
        mux.begin("ada")
        mux.begin("rex")
        results = {"ada": [], "rex": []}

        def worker(pid):
            for i in range(30):
                results[pid].append(mux.push(pid, f"{pid[0]}{i}").seq)

        threads = [threading.Thread(target=worker, args=(p,)) for p in ("ada", "rex")]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        mux.finish("ada")
        mux.finish("rex")
        events = mux.drain()
        all_seqs = [e.seq for e in events]
        self.assertEqual(len(all_seqs), len(set(all_seqs)))  # unique global ids
        # per-speaker push order preserved inside each thread
        for pid in ("ada", "rex"):
            self.assertEqual(results[pid], sorted(results[pid]))
        stats = mux.stats()
        self.assertEqual(stats["personas"]["ada"]["chunks"], 30)
        self.assertEqual(stats["personas"]["rex"]["chunks"], 30)

    def test_validation_and_reset(self):
        mux = self.make_mux()
        with self.assertRaises(SSEMultiplexerError):
            mux.begin("ghost")
        with self.assertRaises(SSEMultiplexerError):
            mux.push("ghost", "x")
        with self.assertRaises(SSEMultiplexerError):
            mux.push("", "x")
        with self.assertRaises(SSEMultiplexerError):
            mux.push("ada", None)
        mux.begin("ada")
        with self.assertRaises(SSEMultiplexerError):
            mux.begin("ada")  # already streaming
        with self.assertRaises(SSEMultiplexerError):
            mux.finish("rex")  # not streaming
        with self.assertRaises(SSEMultiplexerError):
            mux.remove_persona("ada")  # active
        with self.assertRaises(SSEMultiplexerError):
            mux.reset()  # active
        mux.finish("ada")
        mux.reset()
        self.assertEqual(mux.stats()["seq"], 0)
        with self.assertRaises(SSEMultiplexerError):
            mux.remove_persona("ghost")
        mux.remove_persona("tess")
        self.assertEqual({p["persona_id"] for p in mux.personas()}, {"ada", "rex"})
        with self.assertRaises(SSEMultiplexerError):
            SSEMultiplexer(heartbeat_seconds=0)

    def test_sse_event_serialisation_and_headers(self):
        ev = SSEEvent(seq=5, event="delta", data={"speaker_id": "ada", "text": "hi"})
        frame = ev.to_sse()
        self.assertEqual(frame, 'id: 5\nevent: delta\ndata: {"speaker_id": "ada", "text": "hi", "seq": 5}\n\n')
        d = ev.to_dict()
        self.assertEqual(d["seq"], 5)
        self.assertEqual(d["event"], "delta")
        mux = self.make_mux()
        headers = mux.sse_headers()
        self.assertIn("text/event-stream", headers["Content-Type"])
        self.assertEqual(headers["Cache-Control"], "no-cache")
        self.assertEqual(headers["X-Accel-Buffering"], "no")


def main():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(SSEMultiplexerTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful():
        print(TOKEN)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
