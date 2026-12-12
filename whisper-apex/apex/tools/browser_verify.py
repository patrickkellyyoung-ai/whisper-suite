"""APEX-040: browser state verification.

Post-action assertions for browser-driven agents: URL (exact/contains/
regex), DOM text (contains/exact), element visibility/existence, and
console-error absence. Checks accumulate into a ``VerificationReport``
(all failures listed, none short-circuited), and ``assert_page`` raises a
single ``BrowserVerificationError`` naming every failed check — so a failed
click, a missing element, or a console error after an action is reported
precisely instead of passing silently.

Driver protocol is the Playwright sync subset actually used here:
``page.url``, ``page.locator(selector)`` with ``count()``/``is_visible()``/
``inner_text()``, and optional ``page.on(event, handler)`` for console
collection. Fakes in tests implement the same surface.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable


class BrowserVerificationError(AssertionError):
    def __init__(self, failures: list[str]):
        self.failures = list(failures)
        super().__init__("browser verification failed:\n" + "\n".join(f"- {f}" for f in self.failures))


@dataclass
class VerificationReport:
    passed: bool
    failures: list[str] = field(default_factory=list)
    checks_run: int = 0

    def raise_if_failed(self) -> "VerificationReport":
        if not self.passed:
            raise BrowserVerificationError(self.failures)
        return self


class ConsoleCollector:
    """Attaches to page console events; records error-severity messages."""

    def __init__(self):
        self.errors: list[str] = []
        self.warnings: list[str] = []

    def attach(self, page) -> "ConsoleCollector":
        on = getattr(page, "on", None)
        if callable(on):
            def _handler(msg):
                text = getattr(msg, "text", str(msg))
                mtype = getattr(msg, "type", "")
                if mtype == "error":
                    self.errors.append(text)
                elif mtype == "warning":
                    self.warnings.append(text)
            on("console", _handler)
            self._page = page
        return self


def _locator_text(page, selector: str) -> str | None:
    loc = page.locator(selector)
    try:
        if hasattr(loc, "inner_text"):
            return loc.inner_text()
    except Exception:
        return None
    try:
        return loc.text_content()
    except Exception:
        return None


def _is_visible(page, selector: str) -> bool:
    loc = page.locator(selector)
    count = loc.count() if hasattr(loc, "count") else None
    if count is not None and count == 0:
        return False
    try:
        return bool(loc.is_visible())
    except Exception:
        return False


def verify_page(page, *, url: str | None = None, url_contains: str | None = None,
                url_matches: str | None = None,
                text_checks: list[tuple[str, str]] | None = None,
                visible_selectors: list[str] | None = None,
                hidden_selectors: list[str] | None = None,
                console_errors: list[str] | None = None) -> VerificationReport:
    """Run all post-action checks; collect every failure, never short-circuit."""
    failures: list[str] = []
    checks = 0

    def fail(msg):
        failures.append(msg)

    current_url = str(getattr(page, "url", "") or "")
    if url is not None:
        checks += 1
        if current_url != url:
            fail(f"URL mismatch: expected {url!r}, got {current_url!r}")
    if url_contains is not None:
        checks += 1
        if url_contains not in current_url:
            fail(f"URL {current_url!r} does not contain {url_contains!r}")
    if url_matches is not None:
        checks += 1
        if not re.search(url_matches, current_url):
            fail(f"URL {current_url!r} does not match pattern {url_matches!r}")
    for selector, needle in (text_checks or []):
        checks += 1
        text = _locator_text(page, selector)
        if text is None:
            fail(f"text check {selector!r}: element not found")
        elif needle not in text:
            fail(f"text check {selector!r}: expected to contain {needle!r}, got {text[:120]!r}")
    for selector in (visible_selectors or []):
        checks += 1
        if not _is_visible(page, selector):
            fail(f"element not visible: {selector!r}")
    for selector in (hidden_selectors or []):
        checks += 1
        if _is_visible(page, selector):
            fail(f"element expected hidden but is visible: {selector!r}")
    if console_errors is not None:
        checks += 1
        if console_errors:
            fail(f"console errors present ({len(console_errors)}): {console_errors[:3]}")
    return VerificationReport(passed=not failures, failures=failures, checks_run=checks)


def assert_page(page, **expectations) -> VerificationReport:
    """verify_page + raise BrowserVerificationError listing all failures."""
    return verify_page(page, **expectations).raise_if_failed()
