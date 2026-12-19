"""ATLAS3-185: 20-message coherence and no-degradation check.

Scores a transcript in-process. It does not spawn llama-server.
A run degrades when the second half of assistant replies shrinks
below 45% of the first-half mean, or when assistant text repeats.
"""
from __future__ import annotations

import unittest

TOKEN = "ATLAS3-185_OK"
REQUIRED = 20
SHRINK = 0.45


class CoherenceError(ValueError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def _words(text: str) -> list[str]:
    return [part for part in text.lower().split() if part]


def score_transcript(messages: list[dict]) -> dict:
    if not messages:
        raise CoherenceError("empty")
    if len(messages) != REQUIRED:
        raise CoherenceError("short" if len(messages) < REQUIRED else "long")
    roles = []
    assistants = []
    for index, message in enumerate(messages):
        role = message.get("role")
        content = message.get("content")
        if role not in ("user", "assistant") or not isinstance(content, str) or not content.strip():
            raise CoherenceError("malformed")
        expected = "user" if index % 2 == 0 else "assistant"
        if role != expected:
            raise CoherenceError("malformed")
        roles.append(role)
        if role == "assistant":
            assistants.append(content.strip())
    lengths = [len(_words(text)) for text in assistants]
    if any(count < 1 for count in lengths):
        raise CoherenceError("empty")
    half = len(lengths) // 2
    first = sum(lengths[:half]) / half
    second = sum(lengths[half:]) / (len(lengths) - half)
    ratio = second / first
    unique = len(set(assistants)) / len(assistants)
    repeats = len(assistants) - len(set(assistants))
    degraded = ratio < SHRINK or repeats > 0
    return {
        "messages": len(messages),
        "assistant_turns": len(assistants),
        "first_mean_words": round(first, 3),
        "second_mean_words": round(second, 3),
        "ratio": round(ratio, 3),
        "unique": round(unique, 3),
        "repeats": repeats,
        "degraded": degraded,
    }


def _pair(user: str, assistant: str) -> list[dict]:
    return [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]


def healthy_dialogue() -> list[dict]:
    topics = [
        ("Where is the forge?", "The forge sits west of the market, past the oak."),
        ("Who keeps it?", "Mira keeps the forge and will not sell a cracked blade."),
        ("What does a repair cost?", "A repair costs twelve silver and one strip of leather."),
        ("Is the road safe?", "The north road is watched until dusk, then the wolves move."),
        ("Name the elder.", "Elder Aldric keeps the hall and the old map."),
        ("What grows in the valley?", "Barley grows on the east slope and moss on the stones."),
        ("Any rumor today?", "A cart lost a wheel by the crypt door before noon."),
        ("Can I hire a guide?", "The guide wants eight silver and leaves at the third bell."),
        ("Where do I sleep?", "The inn has a loft bed above the kitchen fire."),
        ("What should I carry?", "Carry a torch, a waterskin, and the iron key."),
    ]
    messages = []
    for user, assistant in topics:
        messages.extend(_pair(user, assistant))
    return messages


class CoherenceTests(unittest.TestCase):
    def test_healthy_twenty_does_not_degrade(self):
        report = score_transcript(healthy_dialogue())
        self.assertEqual(report["messages"], 20)
        self.assertEqual(report["assistant_turns"], 10)
        self.assertFalse(report["degraded"])
        self.assertGreaterEqual(report["ratio"], SHRINK)
        self.assertEqual(report["repeats"], 0)

    def test_shrink_and_edges(self):
        messages = healthy_dialogue()
        for index in range(10, 20, 2):
            messages[index + 1] = {"role": "assistant", "content": "Yes."}
        report = score_transcript(messages)
        self.assertTrue(report["degraded"])
        self.assertLess(report["ratio"], SHRINK)
        with self.assertRaises(CoherenceError) as short:
            score_transcript(messages[:19])
        self.assertEqual(short.exception.code, "short")
        broken = healthy_dialogue()
        broken[0]["content"] = "   "
        with self.assertRaises(CoherenceError) as empty:
            score_transcript(broken)
        self.assertEqual(empty.exception.code, "malformed")
        copied = healthy_dialogue()
        copied[19] = dict(copied[1])
        repeated = score_transcript(copied)
        self.assertGreaterEqual(repeated["repeats"], 1)
        self.assertTrue(repeated["degraded"])


def main() -> None:
    result = unittest.TextTestRunner(verbosity=1).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(CoherenceTests)
    )
    report = score_transcript(healthy_dialogue())
    print(
        f"messages={report['messages']} ratio={report['ratio']} "
        f"unique={report['unique']} degraded={report['degraded']}"
    )
    if result.wasSuccessful() and not report["degraded"]:
        print(TOKEN)
        print("PASS")
    else:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
