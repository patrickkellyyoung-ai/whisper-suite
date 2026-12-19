"""Weighted token-rate fairness limiter for concurrent ATLAS swarm agents.

Each agent receives a weighted share of the sustained token rate and burst
capacity. A shared bucket also caps aggregate inference output, preventing the
sum of agent allowances from exceeding the engine's measured token budget.
All admission/refill operations are serialized under one lock so concurrent
workers cannot overspend either bucket.
"""
from __future__ import annotations

import argparse
import json
import math
import threading
import time
from dataclasses import dataclass
from typing import Mapping, Optional

PASS_TOKEN = "ATLAS3_154_R2_OK"


class FairRateError(ValueError):
    """Invalid limiter configuration or token request."""


@dataclass(frozen=True)
class Admission:
    allowed: bool
    agent: str
    tokens: int
    retry_after_s: float
    global_remaining: float
    agent_remaining: float

    def to_dict(self) -> dict:
        return {"allowed": self.allowed, "agent": self.agent, "tokens": self.tokens,
                "retry_after_s": self.retry_after_s, "global_remaining": self.global_remaining,
                "agent_remaining": self.agent_remaining}


class FairTokenRateLimiter:
    """Thread-safe weighted token bucket limiter.

    ``token_rate`` is the shared sustained output budget in tokens/second.
    ``burst_seconds`` determines the global burst capacity. Agent capacities
    and sustained rates are proportional to configured positive weights.
    Agents are configured up front so fairness shares cannot be changed by
    submitting additional identities while a run is in progress.
    """

    def __init__(self, token_rate: float, agent_weights: Mapping[str, float], *, burst_seconds: float = 1.0):
        if isinstance(token_rate, bool) or not isinstance(token_rate, (int, float)) or not math.isfinite(token_rate) or token_rate <= 0:
            raise FairRateError("token_rate must be a positive finite number")
        if isinstance(burst_seconds, bool) or not isinstance(burst_seconds, (int, float)) or not math.isfinite(burst_seconds) or burst_seconds <= 0:
            raise FairRateError("burst_seconds must be a positive finite number")
        if not isinstance(agent_weights, Mapping) or not agent_weights:
            raise FairRateError("agent_weights must be a non-empty mapping")
        clean: dict[str, float] = {}
        for raw_name, raw_weight in agent_weights.items():
            name = str(raw_name).strip()
            if not name or name in clean:
                raise FairRateError("agent names must be non-empty and unique after trimming")
            if isinstance(raw_weight, bool) or not isinstance(raw_weight, (int, float)) or not math.isfinite(raw_weight) or raw_weight <= 0:
                raise FairRateError(f"weight for {name!r} must be positive and finite")
            clean[name] = float(raw_weight)
        total_weight = math.fsum(clean.values())
        self.token_rate = float(token_rate)
        self.burst_seconds = float(burst_seconds)
        self.agent_weights = clean
        self.global_capacity = self.token_rate * self.burst_seconds
        self._agent_rates = {name: self.token_rate * weight / total_weight for name, weight in clean.items()}
        self._agent_capacities = {name: rate * self.burst_seconds for name, rate in self._agent_rates.items()}
        self._global_tokens = self.global_capacity
        self._agent_tokens = dict(self._agent_capacities)
        self._last_global_time: Optional[float] = None
        self._last_agent_time: dict[str, Optional[float]] = {name: None for name in clean}
        self._allowed = {name: 0 for name in clean}
        self._limited = {name: 0 for name in clean}
        self._lock = threading.RLock()

    def _validate_request(self, agent: str, tokens: int) -> str:
        agent = str(agent).strip() if agent is not None else ""
        if agent not in self.agent_weights:
            raise FairRateError(f"unknown agent {agent!r}; configure its weight before serving")
        if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 1:
            raise FairRateError("tokens must be a positive integer")
        max_agent = self._agent_capacities[agent]
        if tokens > min(self.global_capacity, max_agent):
            raise FairRateError(f"request of {tokens} tokens exceeds burst capacity for {agent} "
                                f"({min(self.global_capacity, max_agent):.3f})")
        return agent

    def reserve(self, agent: str, tokens: int = 1, *, now: Optional[float] = None) -> Admission:
        """Atomically admit a generation token reservation or return retry timing."""
        agent = self._validate_request(agent, tokens)
        ts = time.monotonic() if now is None else now
        if isinstance(ts, bool) or not isinstance(ts, (int, float)) or not math.isfinite(ts):
            raise FairRateError("now must be a finite monotonic timestamp")
        ts = float(ts)
        with self._lock:
            if self._last_global_time is not None and ts < self._last_global_time:
                raise FairRateError("now cannot move backwards")
            last_agent = self._last_agent_time[agent]
            if last_agent is not None and ts < last_agent:
                raise FairRateError("now cannot move backwards for this agent")

            if self._last_global_time is None:
                self._last_global_time = ts
            else:
                elapsed = ts - self._last_global_time
                self._global_tokens = min(self.global_capacity, self._global_tokens + elapsed * self.token_rate)
                self._last_global_time = ts
            if last_agent is None:
                self._last_agent_time[agent] = ts
            else:
                elapsed = ts - last_agent
                self._agent_tokens[agent] = min(self._agent_capacities[agent],
                                                self._agent_tokens[agent] + elapsed * self._agent_rates[agent])
                self._last_agent_time[agent] = ts

            global_deficit = max(0.0, tokens - self._global_tokens)
            agent_deficit = max(0.0, tokens - self._agent_tokens[agent])
            if global_deficit == 0.0 and agent_deficit == 0.0:
                self._global_tokens = max(0.0, self._global_tokens - tokens)
                self._agent_tokens[agent] = max(0.0, self._agent_tokens[agent] - tokens)
                self._allowed[agent] += 1
                return Admission(True, agent, tokens, 0.0, self._global_tokens, self._agent_tokens[agent])

            global_wait = global_deficit / self.token_rate
            agent_wait = agent_deficit / self._agent_rates[agent]
            self._limited[agent] += 1
            retry = max(global_wait, agent_wait)
            return Admission(False, agent, tokens, retry, self._global_tokens, self._agent_tokens[agent])

    def snapshot(self) -> dict:
        """Return a consistent, JSON-safe accounting snapshot."""
        with self._lock:
            return {"token_rate": self.token_rate, "burst_seconds": self.burst_seconds,
                    "global_capacity": self.global_capacity, "global_remaining": self._global_tokens,
                    "agent_rates": dict(self._agent_rates), "agent_capacities": dict(self._agent_capacities),
                    "agent_remaining": dict(self._agent_tokens), "allowed": dict(self._allowed),
                    "limited": dict(self._limited)}


def _self_test() -> None:
    # Equal-weight shares are numerically exact: 12 tokens/s -> 6 each.
    limiter = FairTokenRateLimiter(12, {"ui": 1, "swarm": 1}, burst_seconds=1)
    assert limiter.snapshot()["agent_rates"] == {"ui": 6.0, "swarm": 6.0}
    assert limiter.reserve("ui", 6, now=0).allowed
    assert limiter.reserve("ui", 1, now=0).allowed is False
    retry = limiter.reserve("ui", 1, now=0)
    assert not retry.allowed and abs(retry.retry_after_s - (1 / 6)) < 1e-12
    # One second refills precisely 6 per-agent tokens and 12 shared tokens.
    assert limiter.reserve("ui", 6, now=1).allowed
    assert limiter.reserve("swarm", 6, now=1).allowed

    # Weighted shares and global burst both bind: 3:1 creates capacities 9/3.
    weighted = FairTokenRateLimiter(12, {"priority": 3, "worker": 1}, burst_seconds=1)
    assert weighted.reserve("priority", 9, now=0).allowed
    assert weighted.reserve("worker", 3, now=0).allowed
    assert weighted.reserve("worker", 1, now=0).allowed is False
    try:
        weighted.reserve("unregistered", 1, now=0)
    except FairRateError:
        pass
    else:
        raise AssertionError("unregistered identities must be rejected")
    for tokens in (0, -1, True, 13):
        try:
            weighted.reserve("priority", tokens, now=0)
        except FairRateError:
            pass
        else:
            raise AssertionError(f"invalid token amount {tokens!r} was accepted")
    try:
        weighted.reserve("priority", 1, now=-1)
    except FairRateError:
        pass
    else:
        raise AssertionError("monotonic time reversal was accepted")

    # Simultaneous agents cannot overspend: each of four equal shares admits 4.
    agents = {f"agent-{i}": 1 for i in range(4)}
    concurrent = FairTokenRateLimiter(16, agents, burst_seconds=1)
    barrier = threading.Barrier(4)
    admissions: dict[str, list[bool]] = {name: [] for name in agents}
    result_lock = threading.Lock()

    def contend(name: str) -> None:
        barrier.wait(timeout=2)
        local = [concurrent.reserve(name, 1, now=10).allowed for _ in range(20)]
        with result_lock:
            admissions[name] = local

    threads = [threading.Thread(target=contend, args=(name,)) for name in agents]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=3)
    assert all(not thread.is_alive() for thread in threads)
    assert [sum(admissions[name]) for name in agents] == [4, 4, 4, 4]
    snap = concurrent.snapshot()
    assert sum(snap["allowed"].values()) == 16 and sum(snap["limited"].values()) == 64
    print(f"{PASS_TOKEN} concurrent_agents=4 aggregate=16 shares=4/agent weighted=3:1")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rate", type=float, default=120.0, help="aggregate output budget in tokens/second")
    parser.add_argument("--burst-seconds", type=float, default=1.0)
    parser.add_argument("--agents", default="interactive=2,swarm-1=1,swarm-2=1",
                        help="comma-separated agent=weight entries")
    parser.add_argument("--snapshot", action="store_true")
    args = parser.parse_args(argv)
    try:
        weights = {}
        for entry in args.agents.split(","):
            name, sep, raw_weight = entry.partition("=")
            if not sep or not name.strip():
                raise FairRateError(f"invalid agent weight entry: {entry!r}")
            weights[name.strip()] = float(raw_weight)
        limiter = FairTokenRateLimiter(args.rate, weights, burst_seconds=args.burst_seconds)
        if args.snapshot:
            print(json.dumps(limiter.snapshot(), indent=2, sort_keys=True))
        else:
            _self_test()
        return 0
    except (FairRateError, ValueError) as exc:
        print(f"ATLAS fair scheduler: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
