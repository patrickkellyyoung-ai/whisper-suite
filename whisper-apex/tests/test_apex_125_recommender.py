"""Tests for APEX-125 (apex/eval/recommender.py)."""

import sys

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_apex")

from apex.eval.recommender import EvalMetric, recommend_improvements


def test_safe_recommender() -> None:
    metrics = [
        EvalMetric("pass_rate", current=0.72, baseline=0.90, higher_is_better=True),
        EvalMetric("latency_s", current=1.80, baseline=1.20, higher_is_better=False),
        EvalMetric("mem_mb", current=50.0, baseline=50.0, higher_is_better=False),
    ]
    recs = recommend_improvements(metrics)
    assert len(recs) == 2
    assert recs[0].risk_level == "high"
    assert recs[0].requires_approval is True
    assert all(r.expected_gain > 0 for r in recs)


if __name__ == "__main__":
    test_safe_recommender()
    print("APEX-125 PASS: recommender.py generated safe approval-gated recommendations")