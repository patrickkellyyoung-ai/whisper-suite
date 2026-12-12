"""APEX-067: failure error classifier.

Classifies a real failure trace or log line into one of the six APEX
diagnosis buckets -- SYNTAX, DEPENDENCY, RUNTIME, CONFIG, TIMEOUT or
TEST_ASSERTION -- from concrete, evidence-bearing text (exception names,
compiler/parser messages, missing-module errors, timeout markers, and
assertion output).

Design goals:

* Evidence-based, deterministic. ``classify`` never guesses from tone or
  keywords alone; it matches anchored patterns in the input and returns the
  strongest (highest-priority) reason that fires, together with the matched
  evidence and a confidence hint.
* Priority ordering. Ambiguous text (e.g. a NameError raised while loading
  a config) is assigned the bucket whose pattern is most specific to the
  actual failure: TEST_ASSERTION and SYNTAX position above generic RUNTIME,
  DEPENDENCY above CONFIG-abuse, TIMEOUT recognized by several spellings.
* Multi-line aware. ``classify_log`` tags every distinct failure signature
  in a full build/test log and dedupes repeated occurrences so counts are
  meaningful for a diagnoser.

The classifier intentionally never executes the failed code. It only reads
text, so it is safe for arbitrary logs and runs offline.

Bucket reference:
  SYNTAX         -- parse/compile/format is invalid (Python SyntaxError/
                    IndentationError, JSON/TOML parse errors, sass/tsc/js
                    ``SyntaxError``, unexpected EOF, missing colon/bracket).
  DEPENDENCY     -- a required import/dependency is missing or unresolvable
                    (ModuleNotFoundError, ImportError, 'Cannot find module',
                    pip/npm/cargo resolution failures, missing .dll/.so).
  RUNTIME        -- the program started but blew up at run time (NameError,
                    TypeError, KeyError, IndexError, AttributeError, panic,
                    segmentation fault, generic traceback, unhandled exception).
  CONFIG         -- configuration/environment is malformed or a referenced
                    config/key is missing (bad settings file, missing section,
                    ENV/ENOENT on a config path, config parse failure).
  TIMEOUT        -- the operation exceeded its deadline (TimeoutError,
                    'timed out', 'Timed out', deadline exceeded).
  TEST_ASSERTION -- a test assertion or expectation failed (AssertionError,
                    pytest 'FAILED', 'assert ...', expected/actual mismatch),
                    which is a *test* failure, not a code defect category.
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


class FailureKind(str, Enum):
    SYNTAX = "SYNTAX"
    DEPENDENCY = "DEPENDENCY"
    RUNTIME = "RUNTIME"
    CONFIG = "CONFIG"
    TIMEOUT = "TIMEOUT"
    TEST_ASSERTION = "TEST_ASSERTION"

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return self.value


# A classifier rule: a failure kind plus the anchored patterns that fire it.
# Rules are checked in list order; the first whose pattern matches wins, so
# ordering expresses priority (most specific first).
_RULES: list[tuple[FailureKind, list[str], str]] = [
    # --- SYNTAX (parse/compile/format) ---
    (FailureKind.SYNTAX, [
        r"\bSyntaxError\b",
        r"\bIndentationError\b",
        r"\bTabError\b",
        r"\bParseError\b",
        r"SyntaxError [:(]",        # rustc 'error: ... (syntax error)'
        r"unexpected EOF",
        r"expected expression",
        r"expected [a-z]+ but found",
        r"missing [a-z]+ in [a-z]+",        # 'missing ) in compound statement'
        r"unterminated string",
        r"unmatched [?](\[|\(|\{)",
        r"json\.decode error.*(?:expecting|Extra data|Invalid)",
        r"(?:Invalid|Expecting) JSON",
        r"toml (?:parse|decode) error",
        r"sass.*\b(?:expected|unclosed)",
        r"tsc[^\n]*error TS[0-9]+",
    ], "syntax or parse error"),
    # --- DEPENDENCY (missing/unresolvable) ---
    (FailureKind.DEPENDENCY, [
        r"\bModuleNotFoundError\b",
        r"\bImportError\b",
        r"No module named ['\"]?[\w.:-]+",
        r"Cannot find module ['\"]?[\w@/.:-]+",
        r"Could not (?:resolve|find) (?:module|package|import) ",
        r"No matching distribution found",
        r"Failed to build (?:wheel|install) ",
        r"error: could not find crate",
        r"unresolved import",
        r"error\[E0432\]",             # rust unresolved import / no such module
        r"npm ERR! (?:code |Command failed)",
        r"\bMODULE_NOT_FOUND\b",
        r"\bERR! *[A-Z]+_NOT_FOUND\b",
        r"cannot find (?:the )?package",
        r"is not installed",
        r"failed to load plugin",
        r"(?:missing|no such) .*\.(?:dll|so|dylib|pyd)\b",
        r"Library not loaded",
        r"ImportError: cannot import name",
    ], "missing or unresolvable dependency"),
    # --- TIMEOUT (exceeded deadline) ---
    (FailureKind.TIMEOUT, [
        r"\bTimeoutError\b",
        r"(?:timed? out|Timed out|timeout)",
        r"deadline exceeded",
        r"DeadlineExceeded",
        r"operation timed out",
        r"ETIMEDOUT",
        r"exceeded (?:the )?(?:request|operation) timeout",
        r"exceeded maximum execution time",
    ], "operation timed out"),
    # --- TEST_ASSERTION (assertion/expectation failure) ---
    (FailureKind.TEST_ASSERTION, [
        r"\bAssertionError\b",
        r"\bassert [^\n]+ failed",
        r"assert (?:None|True|==|!=|is )?",
        r"\bFAILED\b",
        r"\bfailures?[:=]",
        r"expected (?:to )?equal [0-9+-]+,? got [0-9+-]+",
        r"(?:expected|want|got) .* but (?:got|want)",
        r"mismatch:",
    ], "test assertion or expectation failure"),
    # --- CONFIG (malformed/missing config or env) ---
    (FailureKind.CONFIG, [
        r"\bConfig(?:(?:uration)?Error|ParseError|Exception)\b",
        r"(?:invalid|bad|malformed).{0,20}(?:config|setting|yaml|toml|json|ini)",
        r"missing (?:required )?(?:key|section|setting|option)",
        r"No section: ['\"]?[\w .:/\\-]+",
        r"no such config",
        r"(?:failed|unable) to (?:read|load|parse) (?:config|settings)",
        r"ENOENT[^\n]*\.(?:yaml|yml|toml|ini|cfg|conf|json|env)\b",
        r"(?:FileNotFoundError|No such file).{0,40}\.(?:yaml|yml|toml|ini|cfg|conf|json|env)\b",
        r"EnvVar|Missing environment",
        r"KeyError[^\n]*\n[^\n]*(?:config|settings|env|\.yaml|\.ini)[.\w]*",
        r"<<<<<<<|>>>>>>>",            # unmerged conflict markers in a settings file
        r"mapping values are not allowed in this context",
        r"could not (?:find|determine) expected character",
        r"while (?:scanning|parsing) a (?:block|map|sequence)",
        r"yaml[.:][ ]?(?:line|parse|scan|load)",
        r"invalid (?:toml|yaml|ini) (?:syntax|structure)",
    ], "malformed or missing configuration"),
    # --- RUNTIME (unhandled exception / crash after startup) ---
    (FailureKind.RUNTIME, [
        r"Traceback \(most recent call last\)",
        r"\bNameError\b",
        r"\bTypeError\b",
        r"\bKeyError\b",
        r"\bIndexError\b",
        r"\bAttributeError\b",
        r"\bRuntimeError\b",
        r"\bReferenceError\b",
        r"\bZeroDivisionError\b",
        r"\bUnboundLocalError\b",
        r"\bStopIteration\b",
        r"\bValueError\b",
        r"\bOSError\b",
        r"\bBrokenPipeError\b",
        r"\bConnectionError\b",
        r"\bSegmentation (?:fault|violation)\b",
        r"\bpanic[!:]",
        r"unhandled exception",
        r"Process finished with exit code \d+",
        r"Exception in thread",
        r"Exception in callback",
    ], "runtime exception or crash"),
]


@dataclass
class Classification:
    """Result of classifying one failure text."""
    kind: FailureKind
    evidence: str = ""          # the exact text that fired the rule
    rule: str = ""              # human description of the matched reason
    confidence: str = "high"    # high|medium|low based on evidence strength

    def to_dict(self) -> dict:
        return {
            "kind": self.kind.value,
            "evidence": self.evidence,
            "rule": self.rule,
            "confidence": self.confidence,
        }


@dataclass
class FailureSignature:
    """A distinct (deduped) failure found in a log."""
    kind: FailureKind
    evidence: str
    count: int = 1

    def to_dict(self) -> dict:
        return {"kind": self.kind.value, "evidence": self.evidence, "count": self.count}


_GENERIC_EVIDENCE = {
    FailureKind.SYNTAX: "parse/compile failed",
    FailureKind.DEPENDENCY: "dependency not found",
    FailureKind.TIMEOUT: "operation timed out",
    FailureKind.TEST_ASSERTION: "assertion failed",
    FailureKind.CONFIG: "config error",
    FailureKind.RUNTIME: "unhandled runtime error",
}


def classify(text: str) -> Classification:
    """Classify a single failure text into exactly one FailureKind.

    The whole input is scanned; the first (highest-priority) rule whose
    pattern fires wins. Multi-line inputs are joined so a traceback plus an
    exception line is seen as one failure.
    """
    hay = text.replace("\r\n", "\n").replace("\r", "\n")
    # A bare invalid JSON/TOML-looking document is a SYNTAX (parse) failure,
    # even when the text is a raw dump with no 'json...error' label.
    stripped = hay.strip()
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            import json as _json
            _json.loads(stripped)
        except Exception:
            return Classification(FailureKind.SYNTAX,
                                  evidence=stripped[:120],
                                  rule="invalid JSON document",
                                  confidence="high")
    for kind, patterns, reason in _RULES:
        for pat in patterns:
            m = re.search(pat, hay, re.IGNORECASE)
            if m:
                evidence = (m.group(0) if m.group(0) else hay).strip()
                confidence = "high" if len(evidence) >= 4 else "medium"
                return Classification(kind, evidence=evidence[:120], rule=reason,
                                      confidence=confidence)
    # No anchored pattern fires: if the caller handed us an exception type we
    # still missed, fall back to a structurally-recognised generic bucket.
    if re.search(r"\b[A-Z]\w*(?:Error|Exception|Crashed|Failed)\b", hay):
        return Classification(FailureKind.RUNTIME,
                              evidence=hay.strip()[:120],
                              rule="unrecognized error signature",
                              confidence="medium")
    return Classification(FailureKind.RUNTIME,
                          evidence=(hay.strip()[:120] or "no evidence"),
                          rule="unknown failure (defaulted to RUNTIME)",
                          confidence="low")


def classify_log(log: str, *, dedupe: bool = True) -> dict:
    """Classify every distinct failure signature in a full build/test log.

    Iterates physical lines, classifies each independently, and dedupes near-
    identical failures so counts are meaningful for a diagnoser. Frame lines
    that carry no error text are skipped. Returns per-kind counts, an ordered
    list of distinct ``FailureSignature`` items, and the ``primary`` kind (the
    one seen most often) that a diagnoser should lead with.
    """
    hay = log.replace("\r\n", "\n")
    sigs: list[FailureSignature] = []
    seen: set[str] = set()
    for raw in hay.split("\n"):
        line = raw.strip()
        if not line:
            continue
        # skip pure frame/breadcrumb lines (indented code, trailing context)
        if line and line[0] in " \t" and not line.startswith("E "):
            cand = classify(line)
            if cand.confidence == "low":
                continue
        c = classify(line)
        if c.confidence == "low" and c.rule.startswith("unknown failure"):
            continue
        if c.confidence == "low" and (c.rule.startswith("unknown") or len(c.evidence) < 4):
            continue
        if dedupe:
            key = f"{c.kind.value}::{c.evidence.lower()}"
            if key in seen:
                continue
            seen.add(key)
        sigs.append(FailureSignature(c.kind, c.evidence))
    counts: dict[str, int] = {}
    for s in sigs:
        counts[s.kind.value] = counts.get(s.kind.value, 0) + 1
    primary = (max(counts, key=counts.get) if counts else FailureKind.RUNTIME.value)
    return {"primary": primary, "counts": counts,
            "signatures": [s.to_dict() for s in sigs]}


def _print_summary(results: list[Classification]) -> None:
    counts: dict[str, int] = {}
    for r in results:
        counts[r.kind.value] = counts.get(r.kind.value, 0) + 1
    print("SYNTAX=%d DEPENDENCY=%d RUNTIME=%d CONFIG=%d TIMEOUT=%d TEST_ASSERTION=%d"
          % (counts.get("SYNTAX", 0), counts.get("DEPENDENCY", 0),
             counts.get("RUNTIME", 0), counts.get("CONFIG", 0),
             counts.get("TIMEOUT", 0), counts.get("TEST_ASSERTION", 0)))


def main(argv: list[str] | None = None) -> int:
    """CLI: classify each argument (a file path). Exit 0 on success."""
    argv = list(sys.argv[1:] if argv is None else argv)
    results: list[Classification] = []
    for target in argv:
        p = Path(target)
        if p.is_file():
            text = p.read_text(encoding="utf-8", errors="replace")
        else:
            text = target
        results.append(classify(text))
    _print_summary(results)
    print("APEX067_ERROR_CLASSIFIER_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "Classification",
    "FailureKind",
    "FailureSignature",
    "classify",
    "classify_log",
    "main",
]