"""WHISP-377: ``whisper fix <file.wh>`` -- auto-diagnose and propose a verified patch.

The tool never guesses and never writes blind. It runs the real Whisper
frontend, turns the failure into a :class:`Diagnostic`, asks a small set of
repair rules (and optionally an AI model) for candidate patches, and then
**re-diagnoses every candidate**. Only a patch that removes the reported error,
adds no new error kind and strictly reduces the error count is offered as
verified; ``--write`` applies just that patch, after keeping a ``.bak`` copy.

```console
$ whisper fix broken.wh              # diagnose + show the verified diff
$ whisper fix broken.wh --write      # apply it (unverified patches are refused)
$ whisper fix broken.wh --json       # machine-readable report
```

Repairs implemented (all verified by re-parsing, none hard-coded per file):

* ``unterminated brace block`` -- append the missing closing braces.
* ``unexpected token '}' ...`` -- remove the stray closing brace.
* ``expected ')', found X`` -- close the unmatched parenthesis.
* keyword typos (``fucn``, ``retrun``, ``whlie``, ...) -- spell them correctly.

An ``ai_fn(prompt) -> str`` hook lets an LLM propose a whole replacement file;
its answer goes through the exact same re-diagnosis gate, so a hallucinated fix
is reported as unverified instead of being written.
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import shutil
import sys
import tempfile
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import re as _re_mod

try:  # the real Whisper frontend
    from ..frontend.unified_parser import parse_source as _parse_source
except Exception:  # pragma: no cover - direct script execution
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from whisper_lang.frontend.unified_parser import parse_source as _parse_source  # type: ignore

try:
    from .linter import lint_source as _lint_source
except Exception:  # pragma: no cover - direct script execution
    from whisper_lang.tools.linter import lint_source as _lint_source  # type: ignore

__all__ = [
    "Diagnostic",
    "FixProposal",
    "FixOutcome",
    "diagnose",
    "propose_fixes",
    "fix_file",
    "main",
]

#: Misspellings the repair rules know how to correct.
KEYWORD_TYPOS: Dict[str, str] = {
    "fucn": "fn",
    "fnu": "fn",
    "fnc": "fn",
    "retrun": "return",
    "retur": "return",
    "whlie": "while",
    "wihle": "while",
    "strcut": "struct",
    "sturct": "struct",
    "imoprt": "import",
    "elsee": "else",
    "lte": "let",
    "ture": "true",
    "fasle": "false",
}


@dataclass(frozen=True)
class Diagnostic:
    """One problem found in a source file."""

    code: str
    message: str
    line: int = 1
    col: int = 1
    severity: str = "error"
    hint: str = ""

    @property
    def is_error(self) -> bool:
        return self.severity == "error"

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FixProposal:
    """A candidate patch and the evidence that (or whether) it works."""

    kind: str
    description: str
    diagnostic: Diagnostic
    source: str
    verified: bool = False
    diagnostics_after: Tuple[Diagnostic, ...] = ()
    rule: str = ""
    original: str = field(default="", compare=False, repr=False)

    @property
    def errors_before(self) -> int:
        return 1 if self.diagnostic.is_error else 0

    def diff(self, filename: str = "file.wh") -> str:
        return "".join(
            difflib.unified_diff(
                self.original.splitlines(keepends=True),
                self.source.splitlines(keepends=True),
                fromfile=f"a/{filename}",
                tofile=f"b/{filename}",
            )
        )

    def as_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "description": self.description,
            "rule": self.rule,
            "verified": self.verified,
            "diagnostic": self.diagnostic.as_dict(),
            "diagnostics_after": [d.as_dict() for d in self.diagnostics_after],
            "diff": self.diff(),
        }


@dataclass(frozen=True)
class FixOutcome:
    """Everything ``whisper fix`` learned about one file."""

    path: Optional[str]
    source: str
    diagnostics: Tuple[Diagnostic, ...]
    proposals: Tuple[FixProposal, ...] = ()
    applied: Optional[FixProposal] = None
    after: Optional[str] = None

    @property
    def error_count(self) -> int:
        return sum(1 for d in self.diagnostics if d.is_error)

    @property
    def verified(self) -> Tuple[FixProposal, ...]:
        return tuple(p for p in self.proposals if p.verified)

    @property
    def clean(self) -> bool:
        return self.error_count == 0

    def diff(self) -> str:
        if self.applied is not None:
            return self.applied.diff(Path(self.path or "file.wh").name)
        best = self.verified[0] if self.verified else None
        return best.diff(Path(self.path or "file.wh").name) if best else ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            "path": self.path,
            "clean_before": self.clean,
            "error_count": self.error_count,
            "diagnostics": [d.as_dict() for d in self.diagnostics],
            "proposals": [p.as_dict() for p in self.proposals],
            "applied": self.applied.kind if self.applied else None,
            "verified_patch": bool(self.applied and self.verified),
        }


# --------------------------------------------------------------- diagnostics
def _error_code(message: str) -> str:
    lowered = message.lower()
    if "unterminated" in lowered:
        return "E-UNTERMINATED"
    if "expected ')'" in lowered or "expected ']'" in lowered:
        return "E-UNBALANCED"
    if "unexpected token" in lowered:
        return "E-UNEXPECTED"
    if "expected" in lowered:
        return "E-EXPECTED"
    return "E-SYNTAX"


def _span_of(exc: BaseException) -> Tuple[int, int]:
    span = getattr(exc, "span", None)
    line = getattr(span, "line", None)
    col = getattr(span, "col", None)
    if line is None:
        # ParseError's message ends with "(line N, col M)".
        text = str(exc)
        if "(line " in text:
            tail = text.rsplit("(line ", 1)[1].rstrip(")")
            try:
                line_part, col_part = tail.split(", col ")
                return int(line_part), int(col_part)
            except (ValueError, IndexError):
                pass
    return int(line or 1), int(col or 1)


def diagnose(source: str, path: Optional[str] = None) -> List[Diagnostic]:
    """Run the real frontend and linter over ``source``.

    A file that does not parse yields exactly one error diagnostic (further
    checks would be noise on a broken tree). A file that parses yields the
    linter's warnings.
    """
    try:
        _parse_source(source)
    except SyntaxError as exc:
        line, col = _span_of(exc)
        message = str(exc)
        return [Diagnostic(_error_code(message), message, line, col, "error",
                           hint="run `whisper fix <file>` for a proposed repair")]
    except Exception as exc:  # a crash is a diagnostic too, never a silent pass
        return [Diagnostic("E-INTERNAL", f"{type(exc).__name__}: {exc}", 1, 1, "error")]

    found: List[Diagnostic] = []
    for finding in _lint_source(source):
        rule = getattr(finding, "rule", "lint")
        message = getattr(finding, "message", str(finding))
        line = int(getattr(finding, "line", 1) or 1)
        found.append(Diagnostic(f"W-{rule}", message, line, 1, "warning"))
    return found


# ------------------------------------------------------------------- editing
def _scan(source: str) -> str:
    """Blank out string literals and comments so brace counting is honest."""
    out: List[str] = []
    i, n = 0, len(source)
    while i < n:
        ch = source[i]
        if ch in "\"'":
            quote = ch
            out.append(" ")
            i += 1
            while i < n and source[i] != quote:
                if source[i] == "\\" and i + 1 < n:
                    i += 1
                i += 1
            i += 1
            out.append(" ")
            continue
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            while i < n and source[i] != "\n":
                i += 1
            continue
        if ch == "#":
            while i < n and source[i] != "\n":
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _brace_balance(source: str) -> int:
    code = _scan(source)
    return code.count("{") - code.count("}")


def _line_at(source: str, line: int) -> str:
    lines = source.splitlines(keepends=True)
    if 1 <= line <= len(lines):
        return lines[line - 1]
    return ""


def _indent_of(line: str) -> str:
    return line[: len(line) - len(line.lstrip())]


def _unterminated_brace_fix(source: str, diag: Diagnostic) -> Optional[FixProposal]:
    missing = _brace_balance(source)
    if missing <= 0:
        return None
    lines = source.splitlines(keepends=True)
    last = lines[-1] if lines else ""
    indent = _indent_of(last) if last.strip() else ""
    addition = "".join(f"{indent}}}{os.linesep}" for _ in range(missing))
    if source and not source.endswith(("\n", "\r")):
        addition = os.linesep + addition
    candidate = source + addition
    return FixProposal(
        kind="close-braces",
        description=f"append {missing} missing closing brace(s)",
        diagnostic=diag,
        source=candidate,
        original=source,
        rule="close-braces",
    )


def _stray_brace_fix(source: str, diag: Diagnostic) -> Optional[FixProposal]:
    if _brace_balance(source) >= 0:
        return None
    lines = source.splitlines(keepends=True)
    line_no = min(max(diag.line, 1), len(lines))
    target = lines[line_no - 1]
    brace_at = target.find("}")
    if brace_at < 0:
        for offset, candidate_line in enumerate(lines):
            if "}" in candidate_line:
                line_no, brace_at, target = offset + 1, candidate_line.find("}"), candidate_line
                break
        else:
            return None
    rest = target[:brace_at] + target[brace_at + 1:]
    if not rest.strip():
        del lines[line_no - 1]
    else:
        lines[line_no - 1] = rest
    return FixProposal(
        kind="remove-stray-brace",
        description=f"remove the stray closing brace on line {line_no}",
        diagnostic=diag,
        source="".join(lines),
        original=source,
        rule="remove-stray-brace",
    )


def _missing_paren_fix(source: str, diag: Diagnostic) -> Optional[FixProposal]:
    if "expected ')'" in diag.message:
        opener, closer = "(", ")"
    elif "expected ']'" in diag.message:
        opener, closer = "[", "]"
    else:
        return None
    lines = source.splitlines(keepends=True)
    if not (1 <= diag.line <= len(lines)):
        return None
    line = lines[diag.line - 1]
    col = max(diag.col - 1, 0)
    # Insert the closer just before the token the parser choked on.
    while col > 0 and line[col - 1] == " ":
        col -= 1
    if line[col:col + 1] not in {"]", ")"}:
        lines[diag.line - 1] = line[:col] + closer + line[col:]
    else:
        return None
    candidate = "".join(lines)
    if _scan(candidate).count(opener) > _scan(candidate).count(closer):
        return None
    return FixProposal(
        kind="close-paren",
        description=f"insert the missing '{closer}' on line {diag.line}",
        diagnostic=diag,
        source=candidate,
        original=source,
        rule="close-paren",
    )


def _typo_pattern(word: str):
    return _re_mod.compile(rf"(?<![A-Za-z0-9_]){_re_mod.escape(word)}(?![A-Za-z0-9_])")


def _keyword_typo_fix(source: str, diag: Diagnostic) -> Optional[FixProposal]:
    """Correct the first misspelled keyword, preferring the reported line."""
    lines = source.splitlines(keepends=True)
    reported = _line_at(source, diag.line)
    candidates = [diag.line] if reported else []
    candidates.extend(n for n in range(1, len(lines) + 1) if n != diag.line)
    for lineno in candidates:
        if not (1 <= lineno <= len(lines)):
            continue
        line = lines[lineno - 1]
        for typo, correct in KEYWORD_TYPOS.items():
            pattern = _typo_pattern(typo)
            if not pattern.search(line):
                continue
            lines[lineno - 1] = pattern.sub(correct, line, count=1)
            return FixProposal(
                kind="fix-keyword",
                description=f"line {lineno}: `{typo}` -> `{correct}`",
                diagnostic=diag,
                source="".join(lines),
                original=source,
                rule="fix-keyword",
            )
    return None


_VERIFIERS: Tuple[Callable[[str, Diagnostic], Optional[FixProposal]], ...] = (
    _unterminated_brace_fix,
    _stray_brace_fix,
    _missing_paren_fix,
    _keyword_typo_fix,
)


# ------------------------------------------------------------------ proposals
def _verify(original: str, proposal: FixProposal) -> FixProposal:
    """Re-diagnose the candidate and record whether it is safe to write."""
    before = diagnose(original)
    after = diagnose(proposal.source)
    codes_before = {d.code for d in before}
    errors_before = [d for d in before if d.is_error]
    errors_after = [d for d in after if d.is_error]
    targeted_gone = all(d.code != proposal.diagnostic.code for d in errors_after)
    no_new_codes = {d.code for d in errors_after} <= codes_before
    verified = targeted_gone and no_new_codes and len(errors_after) < max(len(errors_before), 1)
    return replace(proposal, verified=verified, diagnostics_after=tuple(after), original=original)


def _extract_source(text: str) -> str:
    """Take the code out of a fenced block when an AI answers with markdown."""
    marker = "```"
    if marker in text:
        first = text.split(marker, 1)[1]
        if "\n" in first:
            body = first.split("\n", 1)[1]
            if marker in body:
                return body.split(marker, 1)[0]
    return text


def _ai_proposals(
    source: str,
    diagnostics: Sequence[Diagnostic],
    ai_fn: Callable[[str], str],
) -> List[FixProposal]:
    if not diagnostics or not any(d.is_error for d in diagnostics):
        return []
    first = diagnostics[0]
    prompt = (
        "Fix this Whisper (.wh) source. It fails with the diagnostic below.\n"
        f"Diagnostic: {first.message} (line {first.line}, col {first.col})\n"
        "Reply with the complete corrected file, no prose.\n\n"
        f"```whisper\n{source}\n```\n"
    )
    try:
        answer = ai_fn(prompt)
    except Exception:
        return []
    if not isinstance(answer, str) or not answer.strip():
        return []
    candidate = _extract_source(answer)
    if candidate.strip() == source.strip() or not candidate.strip():
        return []
    proposal = FixProposal(
        kind="ai-rewrite",
        description=f"AI rewrite addressing: {first.message}",
        diagnostic=first,
        source=candidate,
        original=source,
        rule="ai-rewrite",
    )
    return [_verify(source, proposal)]


def _chain_repair(source: str, max_steps: int = 8) -> Tuple[str, List[str]]:
    """Apply repairs one at a time, re-diagnosing after every step.

    A broken file usually hides a second error behind the first, so a single
    rule can never be verified alone. Returns the repaired text and the list of
    steps taken; the caller still has to verify the result.
    """
    current = source
    steps: List[str] = []
    for _ in range(max_steps):
        errors = [d for d in diagnose(current) if d.is_error]
        if not errors:
            break
        for verifier in _VERIFIERS:
            proposal = verifier(current, errors[0])
            if proposal is None or proposal.source == current:
                continue
            current = proposal.source
            steps.append(proposal.description)
            break
        else:
            break  # no rule matched: stop rather than spin
    return current, steps


def propose_fixes(
    source: str,
    diagnostics: Optional[Sequence[Diagnostic]] = None,
    *,
    ai_fn: Optional[Callable[[str], str]] = None,
) -> List[FixProposal]:
    """Candidate patches for ``source``, each already re-diagnosed.

    The first proposal is the chained repair (every step re-diagnosed, verified
    only if the end result parses with no errors), followed by the individual
    single-step patches and, when ``ai_fn`` is given, one AI candidate. Nothing
    is written to disk here.
    """
    found = list(diagnostics) if diagnostics is not None else diagnose(source)
    if not found:
        return []
    proposals: List[FixProposal] = []
    target = next((d for d in found if d.is_error), found[0])

    repaired, steps = _chain_repair(source)
    if steps:
        chain = FixProposal(
            kind="repair-chain",
            description="; ".join(steps),
            diagnostic=target,
            source=repaired,
            original=source,
            rule="repair-chain",
        )
        proposals.append(_verify(source, chain))

    for verifier in _VERIFIERS:
        proposal = verifier(source, target)
        if proposal is None or proposal.source == source:
            continue
        proposals.append(_verify(source, proposal))
    if ai_fn is not None:
        proposals.extend(_ai_proposals(source, found, ai_fn))
    # Verified first, then the biggest step towards a clean file.
    proposals.sort(
        key=lambda p: (
            not p.verified,
            len([d for d in p.diagnostics_after if d.is_error]),
            len(p.source) - len(source),
        )
    )
    return proposals


def fix_file(
    path: os.PathLike[str] | str,
    *,
    apply: bool = False,
    ai_fn: Optional[Callable[[str], str]] = None,
    backup: bool = True,
) -> FixOutcome:
    """Diagnose ``path``, propose repairs and optionally write the verified one.

    ``apply=True`` refuses to touch the file unless a **verified** patch exists,
    and keeps ``<file>.bak`` unless ``backup=False``.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    source = file_path.read_text(encoding="utf-8")
    diagnostics = diagnose(source, str(file_path))
    proposals = propose_fixes(source, diagnostics, ai_fn=ai_fn)
    outcome = FixOutcome(path=str(file_path), source=source, diagnostics=tuple(diagnostics),
                         proposals=tuple(proposals))
    if not apply or not proposals:
        return outcome
    best = next((p for p in proposals if p.verified), None)
    if best is None:
        return outcome
    if backup:
        shutil.copy2(file_path, file_path.with_suffix(file_path.suffix + ".bak"))
    tmp_fd, tmp_name = tempfile.mkstemp(prefix=file_path.name, dir=str(file_path.parent))
    try:
        with os.fdopen(tmp_fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(best.source)
        os.replace(tmp_name, file_path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return replace(outcome, applied=best, after=best.source)


# ------------------------------------------------------------------------ CLI
def _print_outcome(outcome: FixOutcome, as_json: bool) -> None:
    if as_json:
        print(json.dumps(outcome.as_dict(), indent=2))
        return
    name = outcome.path or "<memory>"
    print(f"whisper fix {name}: {len(outcome.diagnostics)} finding(s)")
    for diag in outcome.diagnostics:
        kind = "error" if diag.is_error else "warning"
        print(f"  {diag.line}:{diag.col} {kind} [{diag.code}] {diag.message}")
    if not outcome.proposals:
        if outcome.error_count:
            print("no automatic repair matched; edit the file or pass --ai")
        return
    for index, proposal in enumerate(outcome.proposals):
        state = "verified" if proposal.verified else "unverified"
        print(f"  patch {index + 1}: {proposal.description} [{state}]")
    best = next((p for p in outcome.proposals if p.verified), None)
    if best is not None:
        print(best.diff(Path(name).name).rstrip())
    if outcome.applied is not None:
        print(f"applied: {outcome.applied.description}")
    elif best is not None:
        print("(dry run: re-run with --write to apply the verified patch)")


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point; with no file argument, runs a self-checking demo."""
    parser = argparse.ArgumentParser(prog="whisper fix", description="Diagnose and repair a .wh file")
    parser.add_argument("file", nargs="?", help="path to a .wh file")
    parser.add_argument("--write", action="store_true", help="apply the verified patch")
    parser.add_argument("--json", action="store_true", help="print a JSON report")
    parser.add_argument("--no-backup", action="store_true", help="do not keep a .bak copy")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.file:
        outcome = fix_file(args.file, apply=args.write, backup=not args.no_backup)
        _print_outcome(outcome, args.json)
        # Exit 0 when the file is fine or a verified repair is available (even in
        # a dry run); only a file we cannot repair is a failure.
        return 0 if (outcome.clean or outcome.applied is not None or outcome.verified) else 1

    # Demo: a real broken file on disk, diagnosed, repaired and re-checked.
    with tempfile.TemporaryDirectory() as tmp:
        sample = Path(tmp) / "broken.wh"
        sample.write_text(
            "fucn main() {\n"
            "    let row = (1 + 2;\n"
            "    return row;\n",
            encoding="utf-8",
        )
        before = fix_file(sample)
        assert before.error_count >= 1, "the sample must really fail to parse"
        assert before.verified, "a verified repair must exist"
        after = fix_file(sample, apply=True)
        assert after.applied is not None and after.applied.verified
        assert sample.with_suffix(".wh.bak").exists(), "a backup is kept"
        reparsed = diagnose(sample.read_text(encoding="utf-8"))
        assert not [d for d in reparsed if d.is_error], reparsed
        print(f"demo: repaired {before.applied.kind if before.applied else before.verified[0].kind} "
              f"({before.error_count} error(s) -> 0)")
        print("WHISP-377 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
