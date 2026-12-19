"""Tests for APEX2-074-R2: ATLAS -> Ollama -> Cloud fallback router."""

import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from apex.atlas_v3.fallback_router import (  # noqa: E402
    ERR_ALL_FAILED,
    OUTCOME_ERROR,
    OUTCOME_OK,
    OUTCOME_SKIPPED,
    OUTCOME_TIMEOUT,
    TIER_ATLAS,
    TIER_CLOUD,
    TIER_OLLAMA,
    FallbackRouter,
    RouterError,
)

FAST = 0.5
SLOW = 0.05  # used as a tier that sleeps longer than its timeout


def answer(tag):
    return lambda prompt: f"{tag}:{prompt}"


def sleeper(seconds, tag="slow"):
    def run(prompt):
        time.sleep(seconds)
        return f"{tag}:{prompt}"

    return run


def boom(prompt):
    raise ConnectionError("socket reset")


def router(atlas, ollama, cloud, cloud_enabled=True, t_atlas=FAST, t_ollama=FAST, t_cloud=FAST):
    return FallbackRouter(
        backends={TIER_ATLAS: atlas, TIER_OLLAMA: ollama, TIER_CLOUD: cloud},
        timeouts={TIER_ATLAS: t_atlas, TIER_OLLAMA: t_ollama, TIER_CLOUD: t_cloud},
        cloud_enabled=cloud_enabled,
    )


@pytest.fixture
def make():
    made = []

    def build(*args, **kwargs):
        r = router(*args, **kwargs)
        made.append(r)
        return r

    yield build
    for r in made:
        r.close()


def test_atlas_answers_and_nothing_else_is_tried(make):
    calls = []

    def ollama(p):
        calls.append("ollama")
        return "o"

    r = make(answer("atlas"), ollama, answer("cloud"))
    out = r.route("hi")
    assert out.tier == TIER_ATLAS
    assert out.value == "atlas:hi"
    assert calls == []
    assert [a.outcome for a in out.attempts] == [OUTCOME_OK]


def test_atlas_timeout_falls_to_ollama(make):
    r = make(sleeper(2.0), answer("ollama"), answer("cloud"), t_atlas=0.1)
    out = r.route("q")
    assert out.tier == TIER_OLLAMA
    assert out.attempts[0].outcome == OUTCOME_TIMEOUT
    assert out.attempts[0].elapsed_s >= 0.1
    assert out.attempts[0].elapsed_s < 1.5  # did not wait for the slow tier


def test_atlas_error_falls_to_ollama_with_detail(make):
    r = make(boom, answer("ollama"), answer("cloud"))
    out = r.route("q")
    assert out.tier == TIER_OLLAMA
    assert out.attempts[0].outcome == OUTCOME_ERROR
    assert "socket reset" in out.attempts[0].detail


def test_ollama_timeout_falls_to_cloud_when_enabled(make):
    r = make(boom, sleeper(2.0), answer("cloud"), t_ollama=0.1)
    out = r.route("q")
    assert out.tier == TIER_CLOUD
    assert [a.outcome for a in out.attempts] == [OUTCOME_ERROR, OUTCOME_TIMEOUT, OUTCOME_OK]


def test_cloud_is_skipped_by_default_and_router_fails_cleanly(make):
    r = make(boom, boom, answer("cloud"), cloud_enabled=False)
    with pytest.raises(RouterError) as e:
        r.route("q")
    assert e.value.code == ERR_ALL_FAILED
    assert e.value.attempts[-1].tier == TIER_CLOUD
    assert e.value.attempts[-1].outcome == OUTCOME_SKIPPED


def test_enable_cloud_at_runtime_unlocks_the_last_tier(make):
    r = make(boom, boom, answer("cloud"), cloud_enabled=False)
    r.enable_cloud(True)
    assert r.route("q").tier == TIER_CLOUD


def test_all_tiers_failing_raises_with_every_attempt(make):
    r = make(boom, boom, boom, cloud_enabled=True)
    with pytest.raises(RouterError) as e:
        r.route("q")
    assert [a.tier for a in e.value.attempts] == [TIER_ATLAS, TIER_OLLAMA, TIER_CLOUD]
    assert all(a.outcome == OUTCOME_ERROR for a in e.value.attempts)


def test_custom_tier_order_is_respected(make):
    r = make(answer("atlas"), answer("ollama"), answer("cloud"), cloud_enabled=True)
    out = r.route("q", tiers=(TIER_OLLAMA,))
    assert out.tier == TIER_OLLAMA


def test_unknown_tier_in_order_is_rejected(make):
    r = make(answer("a"), answer("o"), answer("c"))
    with pytest.raises(ValueError):
        r.route("q", tiers=("mars",))


def test_constructor_requires_every_tier_and_positive_timeouts():
    with pytest.raises(ValueError):
        FallbackRouter(backends={TIER_ATLAS: answer("a")},
                       timeouts={TIER_ATLAS: 1.0})
    with pytest.raises(ValueError):
        FallbackRouter(
            backends={TIER_ATLAS: answer("a"), TIER_OLLAMA: answer("o"), TIER_CLOUD: answer("c")},
            timeouts={TIER_ATLAS: 0, TIER_OLLAMA: 1, TIER_CLOUD: 1},
        )


def test_late_result_from_abandoned_tier_is_not_returned(make):
    finished = threading.Event()

    def late(prompt):
        time.sleep(0.3)
        finished.set()
        return "LATE"

    r = make(late, answer("ollama"), answer("cloud"), t_atlas=0.05)
    out = r.route("q")
    assert out.value == "ollama:q"
    finished.wait(timeout=5)  # the abandoned thread still finishes; its value is ignored


def test_timeout_is_wall_clock_not_cpu(make):
    start = time.monotonic()
    r = make(sleeper(5.0), sleeper(5.0), answer("cloud"), t_atlas=0.1, t_ollama=0.1, cloud_enabled=True)
    out = r.route("q")
    elapsed = time.monotonic() - start
    assert out.tier == TIER_CLOUD
    assert elapsed < 3.0


def test_attempts_are_in_the_order_tried(make):
    r = make(boom, sleeper(2.0), answer("cloud"), t_ollama=0.1, cloud_enabled=True)
    out = r.route("q")
    assert [a.tier for a in out.attempts] == [TIER_ATLAS, TIER_OLLAMA, TIER_CLOUD]
