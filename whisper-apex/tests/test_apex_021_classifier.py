"""APEX-021 acceptance: task classification passes a deterministic classification corpus.

Four labelled corpora (see apex_021_corpus.py) keep the accuracy claims honest:
  DEV, HELDOUT_A, HELDOUT_B   were used to build / debug the lexicon  -> regression sets
  HELDOUT_C                    was written afterwards and never tuned on -> the generalisation gate
(first-look results while building: DEV 100%, A 85.4% -> fixed, B 68.3% -> fixed, C 88.3% on its first and only look.)
"""
import collections
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "tests")):
    if p not in sys.path:
        sys.path.insert(0, p)

import apex_021_corpus as K  # noqa: E402
from apex.contracts import ApexError, ChatMessage  # noqa: E402
from apex.providers import classifier as clf  # noqa: E402
from apex.providers.classifier import (  # noqa: E402
    AMBIGUITY_MARGIN, LEXICON, PRIORITY, Classification, TaskCategory, classify, classify_many, classify_messages)

CATS = [c.value for c in TaskCategory]
TUNED = {"DEV": K.DEV, "HELDOUT_A": K.HELDOUT_A, "HELDOUT_B": K.HELDOUT_B}
ALL_LABELLED = K.DEV + K.HELDOUT_A + K.HELDOUT_B + K.HELDOUT_C


def accuracy(data):
    ok = sum(1 for text, label in data if (classify(text).category and classify(text).category.value) == label)
    return ok / len(data)


# ------------------------------------------------------------------------------------------- corpora hygiene
def test_corpora_are_balanced_disjoint_and_well_formed():
    per_category = {"DEV": 15, "HELDOUT_A": 8, "HELDOUT_B": 10, "HELDOUT_C": 10}   # every corpus is exactly balanced
    for name, n in per_category.items():
        data = getattr(K, name)
        assert len(data) == 6 * n, name
        per = collections.Counter(label for _, label in data)
        assert set(per) == set(CATS), name
        assert set(per.values()) == {n}, (name, dict(per))
    texts = [t for t, _ in ALL_LABELLED]
    assert len(texts) == len(set(texts)), "a prompt appears in more than one corpus (leakage)"
    assert all(isinstance(t, str) and t.strip() and l in CATS for t, l in ALL_LABELLED)


# ------------------------------------------------------------------------------------------- accuracy
@pytest.mark.parametrize("name", sorted(TUNED))
def test_tuned_sets_stay_at_or_near_perfect(name):
    acc = accuracy(TUNED[name])
    assert acc >= 0.97, f"{name} regressed to {acc:.1%}"


def test_untouched_heldout_C_is_the_generalisation_gate():
    acc = accuracy(K.HELDOUT_C)
    per_cat = collections.defaultdict(lambda: [0, 0])
    for text, label in K.HELDOUT_C:
        r = classify(text)
        per_cat[label][1] += 1
        per_cat[label][0] += (r.category is not None and r.category.value == label)
    print(f"\n     HELDOUT_C accuracy {acc:.1%}; per-category recall: " + ", ".join(f"{c}={a}/{b}" for c, (a, b) in sorted(per_cat.items())))
    assert acc >= 0.85, f"generalisation gate failed: {acc:.1%} on prompts the lexicon was never tuned on"
    for cat, (a, b) in per_cat.items():
        assert a / b >= 0.6, f"recall for {cat} is only {a}/{b} on unseen prompts"


def test_when_it_answers_it_is_reliable_and_otherwise_it_abstains():
    """No-evidence prompts must abstain (None), never guess; answered prompts must be mostly right."""
    answered = correct = abstained = 0
    for text, label in K.HELDOUT_C:
        r = classify(text)
        if r.category is None:
            abstained += 1
            assert r.confidence == 0.0 and r.ambiguous and all(v == 0.0 for v in r.scores.values())
        else:
            answered += 1
            correct += r.category.value == label
    assert answered + abstained == len(K.HELDOUT_C)
    assert correct / answered >= 0.93, f"precision when answering is {correct}/{answered}"


def test_confident_predictions_are_more_reliable_than_ambiguous_ones():
    confident, hedged = [], []
    for text, label in ALL_LABELLED:
        r = classify(text)
        (hedged if (r.category is None or r.ambiguous) else confident).append(r.category is not None and r.category.value == label)
    assert len(confident) > 100
    acc_conf = sum(confident) / len(confident)
    assert acc_conf >= 0.98, f"non-ambiguous predictions are only {acc_conf:.1%} accurate"
    if hedged:
        assert sum(hedged) / len(hedged) <= acc_conf + 1e-9


def test_mixed_intent_prompts_land_on_an_acceptable_category():
    for text, allowed in K.AMBIGUOUS:
        r = classify(text)
        assert r.category is not None and r.category.value in allowed, (text, r.category, allowed, r.scores)


def test_negative_controls_the_gate_can_fail():
    rng = random.Random(21)
    labels = [l for _, l in K.HELDOUT_C]
    rng.shuffle(labels)
    shuffled = [(t, l) for (t, _), l in zip(K.HELDOUT_C, labels)]
    assert accuracy(shuffled) < 0.4, "shuffled labels should score near chance (1/6)"
    for const in CATS:  # a classifier that always says one thing is exposed by the balanced corpus
        assert sum(1 for _, l in K.HELDOUT_C if l == const) / len(K.HELDOUT_C) <= 0.2


# ------------------------------------------------------------------------------------------- determinism
def test_same_input_same_output_and_pure():
    for text, _ in ALL_LABELLED[:80]:
        a, b = classify(text), classify(text)
        assert a == b and a.to_dict() == b.to_dict()
    assert classify_many([t for t, _ in K.DEV[:20]]) == [classify(t) for t, _ in K.DEV[:20]]


def test_results_are_identical_across_processes_and_hash_seeds():
    sample = [t for t, _ in ALL_LABELLED[::7]]
    code = ("import json,sys; sys.path.insert(0, sys.argv[1]); from apex.providers.classifier import classify; "
            "print(json.dumps([classify(t).to_dict() for t in json.loads(sys.stdin.read())], sort_keys=True))")
    outs = set()
    for seed in ("0", "1", "4242", "random"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        r = subprocess.run([sys.executable, "-I", "-c", code, str(ROOT)], input=json.dumps(sample), capture_output=True, text=True, env=env, timeout=120)
        assert r.returncode == 0, r.stderr
        outs.add(r.stdout)
    assert len(outs) == 1, "classification depends on the process (hash seed / ordering)"
    assert outs.pop() == json.dumps([classify(t).to_dict() for t in sample], sort_keys=True) + "\n"


def test_surface_variations_do_not_change_the_category():
    for text, _ in K.DEV[::5]:
        base = classify(text).category
        assert classify(text.upper()).category == base, text
        assert classify(text.lower()).category == base, text
        assert classify("  \t" + text.replace(" ", "  ") + "\n\n").category == base, text
        assert classify(text.replace("'", "’")).category == base, text
    assert classify("Ｏｐｅｎ the Settings app and click Save").category == TaskCategory.COMPUTER_USE  # fullwidth letters (NFKC)


def test_priority_order_is_complete_and_breaks_ties(monkeypatch):
    assert sorted(c.value for c in PRIORITY) == sorted(CATS) and len(set(PRIORITY)) == 6
    sig = clf._sig
    fake = {c: () for c in TaskCategory}
    fake[TaskCategory.WRITING] = (sig("w", r"zzword", 2.0),)
    fake[TaskCategory.CODING] = (sig("c", r"zzword", 2.0),)
    fake[TaskCategory.RESEARCH] = (sig("r", r"zzword", 2.0),)
    monkeypatch.setattr(clf, "LEXICON", fake)
    r = clf.classify("zzword")
    assert r.category == TaskCategory.CODING            # CODING outranks RESEARCH and WRITING in PRIORITY
    assert r.margin == 0.0 and r.ambiguous and r.secondary == TaskCategory.RESEARCH


def test_repetition_cannot_inflate_a_score():
    one = classify("click the button")
    many = classify("click the button. " * 500)
    assert many.scores == one.scores and many.category == TaskCategory.COMPUTER_USE
    noisy = classify("write " * 200 + "a python function that sorts a list")
    assert noisy.category == TaskCategory.CODING


# ------------------------------------------------------------------------------------------- results & errors
def test_result_structure_and_explanations():
    r = classify("Write a Python function that parses ISO dates and add unit tests in tests/test_dates.py")
    assert r.category == TaskCategory.CODING and 0.0 < r.confidence <= 1.0 and r.margin > 0
    assert list(r.scores) == CATS and list(r.signals) == CATS
    assert r.signals["coding"] and set(r.signals["coding"]) <= {s.name for s in LEXICON[TaskCategory.CODING]}
    assert abs(r.confidence - r.scores["coding"] / sum(r.scores.values())) < 1e-12
    d = r.to_dict()
    assert json.loads(json.dumps(d)) == d and d["category"] == "coding"
    assert isinstance(r, Classification) and r.__dataclass_params__.frozen


@pytest.mark.parametrize("text", ["", "   ", "\n\t", "asdf qwerty zxcv", "\U0001F642\U0001F642", "....", "12", "ok"])
def test_no_evidence_abstains_instead_of_guessing(text):
    r = classify(text)
    assert r.category is None and r.confidence == 0.0 and r.ambiguous and r.secondary is None
    assert classify(text, default=TaskCategory.WRITING).category == TaskCategory.WRITING


def test_default_only_applies_without_evidence():
    assert classify("click the save button", default=TaskCategory.WRITING).category == TaskCategory.COMPUTER_USE


def test_invalid_inputs_raise_apex_errors():
    for bad in (None, 5, b"bytes", ["a"], {"a": 1}):
        with pytest.raises(ApexError) as ei:
            classify(bad)
        assert ei.value.code == "INVALID_PROMPT" and ei.value.recoverable
    with pytest.raises(ApexError) as ei:
        classify("x" * (clf.MAX_PROMPT_CHARS + 1))
    assert ei.value.code == "PROMPT_TOO_LONG"
    classify("x" * clf.MAX_PROMPT_CHARS)   # boundary is allowed
    with pytest.raises(ApexError) as ei:
        classify("hi", default="coding")
    assert ei.value.code == "INVALID_DEFAULT"


def test_classify_messages_uses_the_latest_user_message():
    msgs = [ChatMessage("system", "You are a helpful assistant that writes poems."),
            ChatMessage("user", "Write me a poem about the sea."),
            ChatMessage("assistant", "def poem(): ..."),
            ChatMessage("user", "Now open the browser and click the first result.")]
    assert classify_messages(msgs).category == TaskCategory.COMPUTER_USE
    assert classify_messages(msgs[:3]).category == TaskCategory.WRITING
    with pytest.raises(ApexError) as ei:
        classify_messages([ChatMessage("system", "x"), ChatMessage("assistant", "y")])
    assert ei.value.code == "NO_USER_MESSAGE"


# ------------------------------------------------------------------------------------------- lexicon & robustness
def test_lexicon_is_well_formed():
    assert set(LEXICON) == set(TaskCategory)
    for cat, sigs in LEXICON.items():
        names = [s.name for s in sigs]
        assert len(names) == len(set(names)), f"duplicate signal names in {cat}"
        assert len(sigs) >= 5, cat
        for s in sigs:
            assert s.weight > 0 and s.pattern.pattern, s.name
            assert not s.pattern.search(""), f"{s.name} matches the empty string"


def test_every_category_has_signals_that_really_fire_on_the_corpora():
    fired = collections.defaultdict(set)
    for text, _ in ALL_LABELLED:
        r = classify(text)
        for cat, names in r.signals.items():
            fired[cat].update(names)
    for cat in CATS:
        assert len(fired[cat]) >= 4, (cat, fired[cat])


@pytest.mark.parametrize("make", [
    lambda: "a" * 100_000,
    lambda: "(" * 50_000,
    lambda: "1 " * 50_000,
    lambda: "$ 1 " * 20_000,
    lambda: "if all " * 15_000,
    lambda: "older than " * 15_000,
    lambda: "how many " + "1 " * 30_000,
    lambda: "build me a " + "x " * 40_000,
    lambda: "who " * 30_000,
    lambda: ("word " * 25_000) + "?",
    lambda: "\n".join(["```"] * 20_000),
])
def test_adversarial_long_inputs_finish_quickly(make):
    text = make()
    t0 = time.perf_counter()
    r = classify(text)
    elapsed = time.perf_counter() - t0
    assert isinstance(r, Classification)
    assert elapsed < 2.0, f"{elapsed:.2f}s on a {len(text)}-char adversarial prompt (regex backtracking?)"


def test_throughput():
    prompts = [t for t, _ in ALL_LABELLED] * 3
    t0 = time.perf_counter()
    classify_many(prompts)
    assert time.perf_counter() - t0 < 5.0, "classification is too slow for use on every request"


if __name__ == "__main__":
    rc = pytest.main([__file__, "-q", "-s"])
    if rc == 0:
        print("PASS: deterministic classification corpus - tuned sets near-perfect, untouched held-out set above the gate")
        print("APEX-021 PASS: task classification")
    raise SystemExit(rc)
