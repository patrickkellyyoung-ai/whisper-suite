"""Compatibility engine: walk the six-stage ladder with exact failure reasons (ATLAS-084).

    DISCOVERED -> PARSED -> ARCHITECTURE_RECOGNIZED -> TENSORS_SUPPORTED
               -> BACKEND_SUPPORTED -> INFERENCE_VERIFIED

``evaluate`` stops at the first stage that fails and reports *why* in plain
words plus an ``explanation`` telling the user what to do about it (closest
supported architecture, which dtypes/backends would work, what to re-quantize
to). ``supported`` is True only if the model reached INFERENCE_VERIFIED; the
last stage needs a recorded passing run in a ``CompatMatrix`` for every dtype
the model uses - a model that merely *looks* fine is never called supported.
"""
from __future__ import annotations

import argparse
import difflib
import json
import sys
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Sequence

if __name__ == "__main__":  # allow `python atlas/arch/compat.py`
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from atlas.interfaces import CompatibilityLevel, CompatibilityReport  # noqa: E402

LADDER: tuple[CompatibilityLevel, ...] = (
    CompatibilityLevel.DISCOVERED,
    CompatibilityLevel.PARSED,
    CompatibilityLevel.ARCHITECTURE_RECOGNIZED,
    CompatibilityLevel.TENSORS_SUPPORTED,
    CompatibilityLevel.BACKEND_SUPPORTED,
    CompatibilityLevel.INFERENCE_VERIFIED,
)

# Quantizations we can suggest when a tensor dtype is unsupported (best first).
_FALLBACK_DTYPES = ("Q8_0", "F16", "BF16", "F32")


class CompatError(ValueError):
    pass


@dataclass
class ModelFacts:
    """What is known about a model. All fields are plain data, nothing is probed."""

    model_id: str
    format: str = ""  # "gguf" | "safetensors"
    discovered: bool = True
    discover_error: str = ""
    parsed: bool = False
    parse_error: str = ""
    architecture: Optional[str] = None
    tensor_dtypes: Sequence[str] = ()
    backend: str = "cpu"


@dataclass
class StageResult:
    stage: str
    passed: bool
    reason: str


@dataclass
class Evaluation:
    model_id: str
    reached: Optional[CompatibilityLevel]
    supported: bool
    stages: list[StageResult] = field(default_factory=list)
    failure_stage: Optional[str] = None
    failure_reason: str = ""
    explanation: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "reached": self.reached.value if self.reached else None,
            "supported": self.supported,
            "failure_stage": self.failure_stage,
            "failure_reason": self.failure_reason,
            "explanation": self.explanation,
            "stages": [{"stage": s.stage, "passed": s.passed, "reason": s.reason} for s in self.stages],
        }

    def to_report(self, format_name: str = "", architecture: Optional[str] = None) -> CompatibilityReport:
        """Bridge to the shared ``CompatibilityReport`` dataclass."""
        level = self.reached or CompatibilityLevel.DISCOVERED
        reasons = [self.failure_reason] if self.failure_reason else []
        if self.explanation and not self.supported:
            reasons.append(self.explanation)
        return CompatibilityReport(format_name, architecture, level, self.supported, reasons)


def _norm(x: Any) -> str:
    return str(x or "").strip().lower()


def _fmt_list(items: Iterable[str]) -> str:
    vals = sorted({str(i) for i in items})
    return ", ".join(vals) if vals else "(none registered)"


def _suggest(name: str, options: Iterable[str]) -> Optional[str]:
    opts = {_norm(o): str(o) for o in options}
    hit = difflib.get_close_matches(_norm(name), list(opts), n=1, cutoff=0.75)
    if hit:
        return opts[hit[0]]
    # Prefix relation catches "llama2" -> "llama" which difflib may score low.
    for k, v in opts.items():
        if k and (_norm(name).startswith(k) or k.startswith(_norm(name))):
            return v
    return None


def evaluate(
    facts: ModelFacts,
    *,
    supported_architectures: Iterable[str],
    supported_dtypes: Iterable[str],
    supported_backends: Iterable[str],
    matrix: Any = None,
) -> Evaluation:
    """Walk the ladder. ``matrix`` is an ``atlas.arch.matrix.CompatMatrix`` (or
    anything with a compatible ``lookup``); without it INFERENCE_VERIFIED can
    never be reached."""
    if not facts.model_id or not str(facts.model_id).strip():
        raise CompatError("model_id is required")
    archs = {_norm(a): str(a) for a in supported_architectures if _norm(a)}
    dtypes = {_norm(d): str(d) for d in supported_dtypes if _norm(d)}
    backends = {_norm(b): str(b) for b in supported_backends if _norm(b)}

    ev = Evaluation(model_id=str(facts.model_id).strip(), reached=None, supported=False)

    def ok(level: CompatibilityLevel, reason: str) -> None:
        ev.stages.append(StageResult(level.value, True, reason))
        ev.reached = level

    def fail(level: CompatibilityLevel, reason: str, explanation: str) -> Evaluation:
        ev.stages.append(StageResult(level.value, False, reason))
        for later in LADDER[LADDER.index(level) + 1:]:
            ev.stages.append(StageResult(later.value, False, "not reached"))
        ev.failure_stage = level.value
        ev.failure_reason = reason
        ev.explanation = explanation
        return ev

    # 1. DISCOVERED
    if not facts.discovered:
        why = facts.discover_error or "path was not found"
        return fail(CompatibilityLevel.DISCOVERED, why,
                    "Check that the model path exists and is readable, then rescan.")
    ok(CompatibilityLevel.DISCOVERED, "model file found")

    # 2. PARSED
    if not facts.parsed:
        why = facts.parse_error or "container could not be parsed"
        return fail(CompatibilityLevel.PARSED, why,
                    "The file is not a valid GGUF/safetensors container. Re-download it or "
                    "check it was not truncated.")
    ok(CompatibilityLevel.PARSED, f"{facts.format or 'container'} header parsed")

    # 3. ARCHITECTURE_RECOGNIZED
    arch = _norm(facts.architecture)
    if not arch:
        return fail(CompatibilityLevel.ARCHITECTURE_RECOGNIZED,
                    "no architecture field in model metadata",
                    "The metadata has no general.architecture / model_type. Use a model "
                    f"whose architecture is one of: {_fmt_list(archs.values())}.")
    if arch not in archs:
        near = _suggest(arch, archs.values())
        hint = f" Closest supported architecture: {near}." if near else ""
        return fail(CompatibilityLevel.ARCHITECTURE_RECOGNIZED,
                    f"architecture {facts.architecture!r} is not supported",
                    f"Supported architectures: {_fmt_list(archs.values())}.{hint} "
                    "Pick a model from a supported family or add an architecture plugin.")
    ok(CompatibilityLevel.ARCHITECTURE_RECOGNIZED, f"architecture {archs[arch]} supported")

    # 4. TENSORS_SUPPORTED
    seen = [str(d) for d in facts.tensor_dtypes if _norm(d)]
    if not seen:
        return fail(CompatibilityLevel.TENSORS_SUPPORTED, "no tensor dtypes were reported",
                    "The model lists no tensors; the file is empty or its tensor table is unreadable.")
    bad = sorted({d for d in seen if _norm(d) not in dtypes}, key=str.lower)
    if bad:
        usable = [d for d in _FALLBACK_DTYPES if _norm(d) in dtypes]
        advice = (f" Re-quantize or download this model as {' or '.join(usable)}."
                  if usable else "")
        return fail(CompatibilityLevel.TENSORS_SUPPORTED,
                    f"unsupported tensor dtype(s): {', '.join(bad)}",
                    f"Supported dtypes: {_fmt_list(dtypes.values())}.{advice}")
    ok(CompatibilityLevel.TENSORS_SUPPORTED, f"all dtypes supported ({', '.join(sorted(set(seen), key=str.lower))})")

    # 5. BACKEND_SUPPORTED
    be = _norm(facts.backend)
    if be not in backends:
        return fail(CompatibilityLevel.BACKEND_SUPPORTED,
                    f"backend {facts.backend!r} is not available",
                    f"Available backends: {_fmt_list(backends.values())}. "
                    "Select one of them or install the missing backend.")
    ok(CompatibilityLevel.BACKEND_SUPPORTED, f"backend {backends[be]} available")

    # 6. INFERENCE_VERIFIED - needs a recorded passing run for every dtype used.
    if matrix is None:
        return fail(CompatibilityLevel.INFERENCE_VERIFIED,
                    "no verification record available",
                    "Run the golden-fixture inference check for this combination and record it "
                    "in the compatibility matrix.")
    unverified = []
    for d in sorted(set(seen), key=str.lower):
        cell = matrix.lookup(format=facts.format or "unknown", arch=arch, dtype=d, backend=be)
        if not cell.get("verified"):
            unverified.append(f"{d} ({cell.get('note') or 'untested'})")
    if unverified:
        return fail(CompatibilityLevel.INFERENCE_VERIFIED,
                    f"no passing inference run for: {', '.join(unverified)}",
                    f"{archs[arch]} on {backends[be]} is recognized but not verified for these "
                    "dtypes. It is NOT reported as supported until a run passes.")
    ok(CompatibilityLevel.INFERENCE_VERIFIED, "passing inference run recorded for every dtype")
    ev.supported = True
    return ev


def render_table(ev: Evaluation) -> str:
    lines = [f"model: {ev.model_id}  reached: {ev.reached.value if ev.reached else '-'}  supported: {ev.supported}"]
    for s in ev.stages:
        lines.append(f"  [{'x' if s.passed else ' '}] {s.stage:<24} {s.reason}")
    if ev.explanation:
        lines.append(f"  -> {ev.explanation}")
    return "\n".join(lines)


def _selftest() -> int:
    from atlas.arch.matrix import CompatMatrix

    archs, dts, bes = ("llama", "qwen2"), ("F32", "F16", "Q8_0"), ("cpu", "cuda")
    m = CompatMatrix()
    for d in ("Q8_0", "F32"):
        m.record(format="gguf", arch="llama", dtype=d, backend="cpu", verified=True, note="golden")

    def run(**kw):
        base = dict(model_id="m", format="gguf", parsed=True, architecture="llama",
                    tensor_dtypes=["Q8_0", "F32"], backend="cpu")
        base.update(kw)
        return evaluate(ModelFacts(**base), supported_architectures=archs,
                        supported_dtypes=dts, supported_backends=bes, matrix=m)

    good = run()
    assert good.supported and good.reached is CompatibilityLevel.INFERENCE_VERIFIED
    bad_arch = run(architecture="mamba")
    assert not bad_arch.supported and bad_arch.failure_stage == "ARCHITECTURE_RECOGNIZED"
    assert "llama" in bad_arch.explanation
    bad_q = run(tensor_dtypes=["Q2_K"])
    assert bad_q.failure_stage == "TENSORS_SUPPORTED" and "Q2_K" in bad_q.failure_reason
    assert "Q8_0" in bad_q.explanation
    print(render_table(bad_q))
    print("ATLAS_084_OK")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate the compatibility ladder from a JSON facts file.")
    ap.add_argument("--facts", help="JSON file: {facts:{...}, supported_architectures:[], supported_dtypes:[], supported_backends:[]}")
    args = ap.parse_args(list(argv) if argv is not None else None)
    if not args.facts:
        return _selftest()
    with open(args.facts, encoding="utf-8") as fh:
        spec = json.load(fh)
    ev = evaluate(ModelFacts(**spec["facts"]),
                  supported_architectures=spec.get("supported_architectures", ()),
                  supported_dtypes=spec.get("supported_dtypes", ()),
                  supported_backends=spec.get("supported_backends", ()))
    print(render_table(ev))
    return 0 if ev.supported else 2


if __name__ == "__main__":
    sys.exit(main())
