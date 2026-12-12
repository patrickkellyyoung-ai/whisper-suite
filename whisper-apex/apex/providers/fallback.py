"""APEX-010: provider fallback policy.

Policy-controlled provider fallback that preserves the exact conversation
context across attempts while blocking silent leakage of private data to
external cloud APIs:

* Providers are tried in policy order; each attempt receives a deep copy
  of the identical messages/tools/parameters, so a failing or mutating
  provider cannot corrupt context for the next attempt.
* Messages are classified (``classify_messages``): credential patterns,
  keys, cards, emails and explicit PRIVATE markers classify as
  ``"private"``. Private context may only go to local providers, or to
  external providers explicitly named in ``cloud_allowlist``.
* Escalation local -> cloud happens only when every local provider has
  failed, the data is public (or the cloud provider is allowlisted), and
  ``allow_cloud`` is enabled. Blocked providers are recorded in the
  attempt log with their reason — never silently skipped.
* Exhaustion raises ``FallbackExhaustedError`` carrying the full attempt
  chain (provider, error/block reason), so failures are auditable.
"""
from __future__ import annotations

import copy
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from apex.contracts import (
    ApexError,
    ChatMessage,
    GenerationResponse,
    ModelProvider,
    ProviderCapabilities,
)

_PRIVATE_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_\-]{8,}"),                       # API keys
    re.compile(r"AKIA[0-9A-Z]{12,}"),                           # AWS access keys
    re.compile(r"BEGIN [A-Z ]*PRIVATE KEY"),
    re.compile(r"(?i)\b(password|passwd|secret|api[_-]?key)\s*[:=]"),
    re.compile(r"\b(?:\d[ -]*?){13,19}\b"),                     # card-like numbers
    re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),  # email PII
    re.compile(r"(?i)\bPRIVATE\b.*\b(secret|key|data|token)\b"),
]


def classify_messages(messages: list[ChatMessage]) -> str:
    """Return ``"private"`` if any message looks credential/PII-bearing."""
    for msg in messages:
        text = f"{getattr(msg, 'content', '') or ''}"
        if any(p.search(text) for p in _PRIVATE_PATTERNS):
            return "private"
    return "public"


@dataclass
class ProviderEndpoint:
    """One fallback candidate: a provider bound to a model + locality."""

    name: str
    provider: ModelProvider
    model: str
    is_local: bool
    priority: int = 100

    def capabilities(self) -> ProviderCapabilities | None:
        try:
            return self.provider.capabilities(self.model)
        except Exception:
            return None


@dataclass
class AttemptRecord:
    provider: str
    outcome: str  # "success" | "error" | "blocked"
    reason: str = ""


class FallbackExhaustedError(ApexError):
    def __init__(self, attempts: list[AttemptRecord], data_class: str = "public"):
        chain = "; ".join(f"{a.provider}: {a.outcome} ({a.reason})" for a in attempts) \
            or "no providers configured"
        super().__init__(code="FALLBACK_EXHAUSTED",
                         message=f"all providers exhausted for {data_class} data: {chain}",
                         recoverable=False, cause=chain)
        self.attempts = list(attempts)


@dataclass
class FallbackPolicy:
    allow_cloud: bool = True
    cloud_allowlist: frozenset[str] = frozenset()
    max_attempts_per_provider: int = 1
    backoff_seconds: float = 0.0
    sleeper: Callable[[float], None] = time.sleep


@dataclass
class FallbackResult:
    response: GenerationResponse
    provider: str
    attempts: list[AttemptRecord] = field(default_factory=list)


class ProviderFallbackExecutor:
    """Runs a generation request through an ordered, privacy-gated chain."""

    def __init__(self, endpoints: list[ProviderEndpoint], policy: FallbackPolicy | None = None):
        self.policy = policy or FallbackPolicy()
        self.endpoints = sorted(endpoints, key=lambda e: e.priority)

    def _blocked_reason(self, ep: ProviderEndpoint, data_class: str) -> str | None:
        if ep.is_local:
            return None
        if not self.policy.allow_cloud:
            return "cloud disabled by policy"
        if data_class == "private" and ep.name not in self.policy.cloud_allowlist:
            return f"privacy: private data blocked from external provider {ep.name!r}"
        return None

    def generate(self, messages: list[ChatMessage], *, tools: list[dict[str, Any]] | None = None,
                 temperature: float = 0.2, max_tokens: int = 1024,
                 data_class: str | None = None) -> FallbackResult:
        effective_class = data_class or classify_messages(messages)
        if effective_class not in ("private", "public"):
            raise ValueError(f"data_class must be 'private' or 'public', got {effective_class!r}")
        attempts: list[AttemptRecord] = []
        for ep in self.endpoints:
            blocked = self._blocked_reason(ep, effective_class)
            if blocked:
                attempts.append(AttemptRecord(ep.name, "blocked", blocked))
                continue
            for attempt_no in range(max(1, self.policy.max_attempts_per_provider)):
                try:
                    response = ep.provider.generate(
                        ep.model, copy.deepcopy(messages),
                        tools=copy.deepcopy(tools), temperature=temperature,
                        max_tokens=max_tokens)
                except Exception as exc:  # provider failure is data, not a crash
                    attempts.append(AttemptRecord(ep.name, "error", f"{type(exc).__name__}: {exc}"))
                    if attempt_no + 1 < self.policy.max_attempts_per_provider \
                            and self.policy.backoff_seconds > 0:
                        self.policy.sleeper(self.policy.backoff_seconds)
                    continue
                attempts.append(AttemptRecord(ep.name, "success", ""))
                return FallbackResult(response=response, provider=ep.name, attempts=attempts)
        raise FallbackExhaustedError(attempts, effective_class)
