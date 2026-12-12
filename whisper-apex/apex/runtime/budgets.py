"""APEX-098: time / token / tool-call resource budgeting.

A ``ResourceBudget`` bounds what one agent run (or sub-agent) may consume:

* **tool calls** - total and per tool name. ``reserve_tool_call`` is an atomic
  check-and-increment: with N threads racing, exactly ``limit`` succeed and a
  rejected attempt changes nothing.
* **tokens** - total, prompt and completion limits. Token cost is only known
  after a model call, so ``charge_tokens`` records the real usage and raises
  ``BudgetExceededError`` if that pushed the run over; ``ensure_can`` /
  ``clamp_max_tokens`` give a pre-flight view so a call can be refused or capped
  before it is made.
* **wall-clock time** - measured on an injectable monotonic clock, with
  ``pause``/``resume`` so time spent waiting on a human or an approval does not
  burn the agent's budget. ``deadline_timeout`` caps a tool timeout at the time
  left.
* **child budgets** - ``spawn_child`` carves a sub-agent budget out of whatever is
  left; the child's usage rolls up into the parent atomically (one shared lock),
  and an exhausted parent blocks every child.
* **durable resume** - ``snapshot`` / ``restore`` carry limits, usage and elapsed
  time across a restart.
* **observability** - ``status`` (OK/WARN/EXHAUSTED per resource), one-shot
  warn/exhausted callbacks, ``remaining`` and ``usage``.

``None`` for a limit means unlimited. Exceeding is always an explicit
``BudgetExceededError`` (code ``BUDGET_EXCEEDED``) naming the resource, limit,
usage and request - never a silent clamp.
"""
from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Mapping, Optional

from apex.contracts import ApexError, GenerationResponse

SNAPSHOT_VERSION = 1
OK, WARN, EXHAUSTED = "OK", "WARN", "EXHAUSTED"

TIME = "time"
TOKENS = "tokens"
PROMPT_TOKENS = "prompt_tokens"
COMPLETION_TOKENS = "completion_tokens"
TOOL_CALLS = "tool_calls"


class BudgetExceededError(ApexError):
    def __init__(self, resource: str, limit: float, used: float, requested: float = 0, *, detail: str = ""):
        msg = f"{resource} budget exceeded: limit {limit}, used {used}" + (f", requested {requested}" if requested else "")
        super().__init__("BUDGET_EXCEEDED", msg + (f" ({detail})" if detail else ""), recoverable=False)
        self.resource, self.limit, self.used, self.requested = resource, limit, used, requested


def _nonneg_int(name: str, v: Any) -> Optional[int]:
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        raise ApexError("INVALID_BUDGET", f"{name} must be a non-negative int or None, got {v!r}")
    return v


@dataclass(frozen=True)
class BudgetLimits:
    max_seconds: Optional[float] = None
    max_tokens: Optional[int] = None
    max_prompt_tokens: Optional[int] = None
    max_completion_tokens: Optional[int] = None
    max_tool_calls: Optional[int] = None
    per_tool_calls: Mapping[str, int] = field(default_factory=dict)
    warn_fraction: float = 0.8

    def __post_init__(self) -> None:
        s = self.max_seconds
        if s is not None and (isinstance(s, bool) or not isinstance(s, (int, float)) or s < 0 or s != s):
            raise ApexError("INVALID_BUDGET", f"max_seconds must be a non-negative number or None, got {s!r}")
        for n in ("max_tokens", "max_prompt_tokens", "max_completion_tokens", "max_tool_calls"):
            _nonneg_int(n, getattr(self, n))
        for tool, n in self.per_tool_calls.items():
            if not isinstance(tool, str) or not tool:
                raise ApexError("INVALID_BUDGET", f"per_tool_calls keys must be non-empty strings, got {tool!r}")
            _nonneg_int(f"per_tool_calls[{tool}]", n)
            if n is None:
                raise ApexError("INVALID_BUDGET", f"per_tool_calls[{tool}] must be an int")
        if not (isinstance(self.warn_fraction, (int, float)) and 0 < self.warn_fraction <= 1):
            raise ApexError("INVALID_BUDGET", f"warn_fraction must be in (0, 1], got {self.warn_fraction!r}")

    def to_dict(self) -> dict:
        return {"max_seconds": self.max_seconds, "max_tokens": self.max_tokens,
                "max_prompt_tokens": self.max_prompt_tokens, "max_completion_tokens": self.max_completion_tokens,
                "max_tool_calls": self.max_tool_calls, "per_tool_calls": dict(self.per_tool_calls),
                "warn_fraction": self.warn_fraction}


@dataclass(frozen=True)
class Usage:
    elapsed_seconds: float
    prompt_tokens: int
    completion_tokens: int
    tool_calls: int
    per_tool_calls: Mapping[str, int]

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> dict:
        return {"elapsed_seconds": self.elapsed_seconds, "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens, "total_tokens": self.total_tokens,
                "tool_calls": self.tool_calls, "per_tool_calls": dict(self.per_tool_calls)}


class ResourceBudget:
    def __init__(self, limits: Optional[BudgetLimits] = None, *, clock: Callable[[], float] = time.monotonic,
                 on_warn: Optional[Callable[[str, float], None]] = None,
                 on_exhausted: Optional[Callable[[str], None]] = None,
                 _parent: Optional["ResourceBudget"] = None):
        self.limits = limits or BudgetLimits()
        self._clock = clock
        self._parent = _parent
        self._lock = _parent._lock if _parent is not None else threading.RLock()  # one lock per budget tree
        self._prompt = self._completion = self._calls = 0
        self._per_tool: dict = {}
        self._elapsed_before = 0.0
        self._running_since: Optional[float] = None
        self._started = False
        self._warned: set = set()
        self._notified_exhausted: set = set()
        self.warnings: list = []
        self._on_warn, self._on_exhausted = on_warn, on_exhausted

    # ------------------------------------------------------------ time
    def start(self) -> "ResourceBudget":
        with self._lock:
            if not self._started:
                self._started, self._running_since = True, self._clock()
        return self

    def _elapsed(self) -> float:
        run = (self._clock() - self._running_since) if self._running_since is not None else 0.0
        return self._elapsed_before + max(0.0, run)

    def elapsed(self) -> float:
        with self._lock:
            return self._elapsed()

    def pause(self) -> None:
        """Stop the clock (e.g. while waiting for a human). No-op if not running."""
        with self._lock:
            if self._running_since is not None:
                self._elapsed_before = self._elapsed()
                self._running_since = None

    def resume(self) -> None:
        with self._lock:
            self._started = True
            if self._running_since is None:
                self._running_since = self._clock()

    def time_remaining(self) -> Optional[float]:
        with self._lock:
            if self.limits.max_seconds is None:
                return None
            return max(0.0, self.limits.max_seconds - self._elapsed())

    def deadline_timeout(self, requested: Optional[float] = None) -> Optional[float]:
        """Timeout to hand a tool: ``requested`` capped at the time left (None if both unlimited)."""
        left = self.time_remaining()
        if left is not None and left <= 0:
            raise BudgetExceededError(TIME, self.limits.max_seconds, self.elapsed(), detail="no time left for this operation")
        if left is None:
            return requested
        return left if requested is None else min(float(requested), left)

    # ------------------------------------------------------------ internals
    def _chain(self) -> Iterator["ResourceBudget"]:
        b: Optional[ResourceBudget] = self
        while b is not None:
            yield b
            b = b._parent

    def _total(self) -> int:
        return self._prompt + self._completion

    def _check_time(self, b: "ResourceBudget") -> None:
        if b.limits.max_seconds is not None and b._started and b._elapsed() >= b.limits.max_seconds:
            raise BudgetExceededError(TIME, b.limits.max_seconds, b._elapsed())

    def _fractions(self) -> dict:
        lim, out = self.limits, {}
        if lim.max_seconds is not None:
            out[TIME] = (self._elapsed() / lim.max_seconds) if lim.max_seconds else 1.0
        for res, used, cap in ((TOKENS, self._total(), lim.max_tokens), (PROMPT_TOKENS, self._prompt, lim.max_prompt_tokens),
                               (COMPLETION_TOKENS, self._completion, lim.max_completion_tokens),
                               (TOOL_CALLS, self._calls, lim.max_tool_calls)):
            if cap is not None:
                out[res] = (used / cap) if cap else 1.0
        for tool, cap in lim.per_tool_calls.items():
            out[f"{TOOL_CALLS}:{tool}"] = (self._per_tool.get(tool, 0) / cap) if cap else 1.0
        return out

    def _notify(self) -> None:
        for b in self._chain():
            for res, frac in b._fractions().items():
                if frac >= 1.0 and res not in b._notified_exhausted:
                    b._notified_exhausted.add(res)
                    if b._on_exhausted:
                        b._on_exhausted(res)
                if frac >= b.limits.warn_fraction and res not in b._warned:
                    b._warned.add(res)
                    b.warnings.append((res, round(frac, 4)))
                    if b._on_warn:
                        b._on_warn(res, frac)

    # ------------------------------------------------------------ tool calls
    def reserve_tool_call(self, name: str = "tool") -> int:
        """Atomically claim one tool call. Raises (changing nothing) if any budget in the tree is full."""
        if not isinstance(name, str) or not name:
            raise ApexError("INVALID_BUDGET", "tool name must be a non-empty string")
        with self._lock:
            self.start()
            for b in self._chain():
                b.start()
                self._check_time(b)
                cap = b.limits.max_tool_calls
                if cap is not None and b._calls + 1 > cap:
                    raise BudgetExceededError(TOOL_CALLS, cap, b._calls, 1)
                tcap = b.limits.per_tool_calls.get(name)
                if tcap is not None and b._per_tool.get(name, 0) + 1 > tcap:
                    raise BudgetExceededError(f"{TOOL_CALLS}:{name}", tcap, b._per_tool.get(name, 0), 1)
            for b in self._chain():
                b._calls += 1
                b._per_tool[name] = b._per_tool.get(name, 0) + 1
            self._notify()
            return self._calls

    def refund_tool_call(self, name: str) -> None:
        with self._lock:
            for b in self._chain():
                if b._per_tool.get(name, 0) > 0:
                    b._per_tool[name] -= 1
                    b._calls = max(0, b._calls - 1)

    @contextmanager
    def tool_call(self, name: str, *, refund_on_error: bool = False) -> Iterator[int]:
        """Reserve a call for the body. A failing body still costs a call unless ``refund_on_error``."""
        n = self.reserve_tool_call(name)
        try:
            yield n
        except BaseException:
            if refund_on_error:
                self.refund_tool_call(name)
            raise

    # ------------------------------------------------------------ tokens
    def _would_exceed(self, b: "ResourceBudget", prompt: int, completion: int) -> Optional[BudgetExceededError]:
        lim = b.limits
        if lim.max_prompt_tokens is not None and b._prompt + prompt > lim.max_prompt_tokens:
            return BudgetExceededError(PROMPT_TOKENS, lim.max_prompt_tokens, b._prompt, prompt)
        if lim.max_completion_tokens is not None and b._completion + completion > lim.max_completion_tokens:
            return BudgetExceededError(COMPLETION_TOKENS, lim.max_completion_tokens, b._completion, completion)
        if lim.max_tokens is not None and b._total() + prompt + completion > lim.max_tokens:
            return BudgetExceededError(TOKENS, lim.max_tokens, b._total(), prompt + completion)
        return None

    def ensure_can(self, *, prompt_tokens: int = 0, completion_tokens: int = 0) -> None:
        """Pre-flight: raise if spending these tokens would exceed any budget. Records nothing."""
        _nonneg_int("prompt_tokens", prompt_tokens), _nonneg_int("completion_tokens", completion_tokens)
        with self._lock:
            self.start()
            for b in self._chain():
                self._check_time(b)
                err = self._would_exceed(b, prompt_tokens, completion_tokens)
                if err:
                    raise err

    def clamp_max_tokens(self, requested: int, *, prompt_tokens: int = 0) -> int:
        """Largest completion cap <= ``requested`` that still fits every budget after ``prompt_tokens``."""
        _nonneg_int("requested", requested), _nonneg_int("prompt_tokens", prompt_tokens)
        with self._lock:
            self.start()
            cap = requested
            for b in self._chain():
                self._check_time(b)
                lim = b.limits
                if lim.max_prompt_tokens is not None and b._prompt + prompt_tokens > lim.max_prompt_tokens:
                    raise BudgetExceededError(PROMPT_TOKENS, lim.max_prompt_tokens, b._prompt, prompt_tokens)
                if lim.max_completion_tokens is not None:
                    cap = min(cap, lim.max_completion_tokens - b._completion)
                if lim.max_tokens is not None:
                    cap = min(cap, lim.max_tokens - b._total() - prompt_tokens)
            if cap <= 0:
                raise BudgetExceededError(TOKENS, self.limits.max_tokens if self.limits.max_tokens is not None else 0,
                                          self._total(), requested, detail="no completion tokens left")
            return cap

    def charge_tokens(self, prompt: int = 0, completion: int = 0) -> None:
        """Record real usage. Usage is always recorded; raises if it left any budget over its limit."""
        _nonneg_int("prompt", prompt), _nonneg_int("completion", completion)
        with self._lock:
            self.start()
            for b in self._chain():
                b._prompt += prompt
                b._completion += completion
            self._notify()
            for b in self._chain():
                lim = b.limits
                if lim.max_prompt_tokens is not None and b._prompt > lim.max_prompt_tokens:
                    raise BudgetExceededError(PROMPT_TOKENS, lim.max_prompt_tokens, b._prompt)
                if lim.max_completion_tokens is not None and b._completion > lim.max_completion_tokens:
                    raise BudgetExceededError(COMPLETION_TOKENS, lim.max_completion_tokens, b._completion)
                if lim.max_tokens is not None and b._total() > lim.max_tokens:
                    raise BudgetExceededError(TOKENS, lim.max_tokens, b._total())

    def charge_response(self, response: GenerationResponse) -> None:
        self.charge_tokens(int(response.prompt_tokens), int(response.completion_tokens))

    # ------------------------------------------------------------ inspection
    def check(self) -> None:
        """Raise if this budget (or an ancestor) is already over a limit or out of time."""
        with self._lock:
            for b in self._chain():
                self._check_time(b)
                lim = b.limits
                if lim.max_tokens is not None and b._total() > lim.max_tokens:
                    raise BudgetExceededError(TOKENS, lim.max_tokens, b._total())
                if lim.max_prompt_tokens is not None and b._prompt > lim.max_prompt_tokens:
                    raise BudgetExceededError(PROMPT_TOKENS, lim.max_prompt_tokens, b._prompt)
                if lim.max_completion_tokens is not None and b._completion > lim.max_completion_tokens:
                    raise BudgetExceededError(COMPLETION_TOKENS, lim.max_completion_tokens, b._completion)

    def usage(self) -> Usage:
        with self._lock:
            return Usage(self._elapsed(), self._prompt, self._completion, self._calls, dict(self._per_tool))

    def remaining(self) -> dict:
        """Remaining allowance per limited resource (own limits only, never negative)."""
        with self._lock:
            lim, out = self.limits, {}
            if lim.max_seconds is not None:
                out[TIME] = max(0.0, lim.max_seconds - self._elapsed())
            for res, used, cap in ((TOKENS, self._total(), lim.max_tokens), (PROMPT_TOKENS, self._prompt, lim.max_prompt_tokens),
                                   (COMPLETION_TOKENS, self._completion, lim.max_completion_tokens),
                                   (TOOL_CALLS, self._calls, lim.max_tool_calls)):
                if cap is not None:
                    out[res] = max(0, cap - used)
            for tool, cap in lim.per_tool_calls.items():
                out[f"{TOOL_CALLS}:{tool}"] = max(0, cap - self._per_tool.get(tool, 0))
            return out

    def status(self) -> dict:
        """``{resource: OK|WARN|EXHAUSTED}`` for every limited resource."""
        with self._lock:
            return {r: (EXHAUSTED if f >= 1.0 else WARN if f >= self.limits.warn_fraction else OK)
                    for r, f in self._fractions().items()}

    # ------------------------------------------------------------ children
    def spawn_child(self, *, max_seconds: Optional[float] = None, max_tokens: Optional[int] = None,
                    max_tool_calls: Optional[int] = None, per_tool_calls: Optional[Mapping[str, int]] = None,
                    **kw: Any) -> "ResourceBudget":
        """Sub-budget capped at what this budget has left; its usage counts against this budget too."""
        rem = self.remaining()

        def cap(requested, key):
            avail = rem.get(key)
            if requested is None:
                return avail
            return requested if avail is None else min(requested, avail)

        child = ResourceBudget(BudgetLimits(
            max_seconds=cap(max_seconds, TIME), max_tokens=cap(max_tokens, TOKENS),
            max_tool_calls=cap(max_tool_calls, TOOL_CALLS), per_tool_calls=dict(per_tool_calls or {}),
            warn_fraction=self.limits.warn_fraction), clock=self._clock, _parent=self, **kw)
        return child

    # ------------------------------------------------------------ durable resume
    def snapshot(self) -> dict:
        with self._lock:
            return {"version": SNAPSHOT_VERSION, "limits": self.limits.to_dict(), "usage": self.usage().to_dict(),
                    "started": self._started, "paused": self._started and self._running_since is None}

    @classmethod
    def restore(cls, snap: Mapping[str, Any], *, clock: Callable[[], float] = time.monotonic, **kw: Any) -> "ResourceBudget":
        if not isinstance(snap, Mapping) or snap.get("version") != SNAPSHOT_VERSION:
            raise ApexError("INVALID_BUDGET_SNAPSHOT", f"unsupported snapshot version {snap.get('version') if isinstance(snap, Mapping) else snap!r}")
        try:
            lim = snap["limits"]
            u = snap["usage"]
            limits = BudgetLimits(lim["max_seconds"], lim["max_tokens"], lim["max_prompt_tokens"], lim["max_completion_tokens"],
                                  lim["max_tool_calls"], dict(lim["per_tool_calls"]), lim["warn_fraction"])
            b = cls(limits, clock=clock, **kw)
            b._prompt, b._completion = _nonneg_int("prompt_tokens", u["prompt_tokens"]) or 0, _nonneg_int("completion_tokens", u["completion_tokens"]) or 0
            b._calls = _nonneg_int("tool_calls", u["tool_calls"]) or 0
            b._per_tool = {str(k): _nonneg_int(f"per_tool_calls[{k}]", v) or 0 for k, v in dict(u["per_tool_calls"]).items()}
            el = float(u["elapsed_seconds"])
            if el < 0 or el != el:
                raise ApexError("INVALID_BUDGET_SNAPSHOT", f"elapsed_seconds must be >= 0, got {el}")
            b._elapsed_before, b._started = el, bool(snap.get("started"))
            if b._started and not snap.get("paused"):
                b._running_since = clock()  # elapsed continues from the restored value
            if sum(b._per_tool.values()) > b._calls:
                raise ApexError("INVALID_BUDGET_SNAPSHOT", "per-tool counts exceed total tool calls")
            b._notify()
            return b
        except KeyError as exc:
            raise ApexError("INVALID_BUDGET_SNAPSHOT", f"snapshot is missing field {exc}") from exc


__all__ = ["BudgetExceededError", "BudgetLimits", "COMPLETION_TOKENS", "EXHAUSTED", "OK", "PROMPT_TOKENS",
           "ResourceBudget", "TIME", "TOKENS", "TOOL_CALLS", "Usage", "WARN"]
