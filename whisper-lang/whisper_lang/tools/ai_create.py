"""Natural-language script builder for ``whisper create "..." -o app.wh``.

Turns a plain-English request into a runnable Whisper program.  The design is
deliberately conservative in two ways:

* **It never emits code it has not checked.**  Every candidate program is
  written to a temporary file and passed through the real ``whisper check``
  front end; a provider's suggestion that does not parse is rejected and the
  deterministic template is used instead.
* **It works offline.**  Built-in templates cover the common requests
  (greeting, countdown, FizzBuzz, factorial, Fibonacci, sums, multiplication
  tables, primes, temperature conversion) so ``whisper create`` is useful in
  CI and on a plane.  An optional ``provider`` callable can supply richer code;
  it goes through the same validation gate.

The language dialect used here is the one the current parser accepts::

    fn main():
        let who = "world"
        print("Hello, " + who)

Example
-------
>>> builder = ScriptBuilder()
>>> script = builder.build("make a countdown from 5")
>>> script.intent
'countdown'
>>> "while n > 0:" in script.code
True
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict,List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "PASS_TOKEN",
    "GeneratedScript",
    "IntentMatch",
    "ScriptBuilder",
    "classify",
    "demo",
    "generate",
    "main",
    "validate_code",
    "INTENTS",
]

PASS_TOKEN = "WHISP-391 PASS"

_REPO_ROOT = Path(__file__).resolve().parents[2]
_NUMBER_RE = re.compile(r"-?\b(\d+)\b")
_QUOTED_RE = re.compile(r"[\"']([^\"']{1,60})[\"']")
_FENCE_RE = re.compile(r"```(?:whisper|wh)?\s*\n(.*?)```", re.DOTALL)


# ------------------------------------------------------------------ intents
@dataclass(frozen=True)
class IntentMatch:
    kind: str
    confidence: float
    params: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GeneratedScript:
    """A generated program plus how it was produced."""

    code: str
    intent: str
    title: str
    confidence: float
    source: str = "template"
    notes: str = ""

    @property
    def lines(self) -> int:
        return len(self.code.splitlines())

    def summary(self) -> str:
        return (f"{self.title} [{self.intent}, {self.source}, "
                f"confidence={self.confidence:.2f}, {self.lines} lines]")


def _first_number(prompt: str, default: int, *, minimum: int = 1,
                  maximum: int = 1000) -> int:
    match = _NUMBER_RE.search(prompt)
    if not match:
        return default
    try:
        value = int(match.group(1))
    except ValueError:  # pragma: no cover - regex guarantees digits
        return default
    return max(minimum, min(maximum, value))


def _quoted(prompt: str) -> Optional[str]:
    match = _QUOTED_RE.search(prompt)
    return match.group(1) if match else None


def _name_after(prompt: str, keyword: str) -> Optional[str]:
    match = re.search(rf"{keyword}\s+([A-Z][a-z]{{1,20}})\b", prompt)
    return match.group(1) if match else None


# ------------------------------------------------------------------ templates
def _greeting(prompt: str) -> str:
    who = _quoted(prompt) or _name_after(prompt, "hello") or _name_after(prompt, "greet")
    if who:
        return (
            "fn main():\n"
            f'    let who = "{who}"\n'
            '    print("Hello, " + who)\n'
        )
    return 'fn main():\n    print("Hello, world!")\n'


def _countdown(prompt: str) -> str:
    start = _first_number(prompt, 5, maximum=100)
    return (
        "fn main():\n"
        f"    var n = {start}\n"
        "    while n > 0:\n"
        "        print(n)\n"
        "        n -= 1\n"
        '    print("Liftoff!")\n'
    )


def _fizzbuzz(prompt: str) -> str:
    limit = _first_number(prompt, 15, maximum=200)
    return (
        "fn main():\n"
        f"    for i in 1..{limit + 1}:\n"
        "        if i % 15 == 0:\n"
        '            print("FizzBuzz")\n'
        "        elif i % 3 == 0:\n"
        '            print("Fizz")\n'
        "        elif i % 5 == 0:\n"
        '            print("Buzz")\n'
        "        else:\n"
        "            print(i)\n"
    )


def _factorial(prompt: str) -> str:
    value = _first_number(prompt, 5, maximum=20)
    return (
        "fn fact(n: Int) -> Int:\n"
        "    if n <= 1:\n"
        "        return 1\n"
        "    return n * fact(n - 1)\n"
        "\n"
        "fn main():\n"
        f"    print(fact({value}))\n"
    )


def _fibonacci(prompt: str) -> str:
    count = _first_number(prompt, 10, maximum=60)
    return (
        "fn fibonacci(n: Int) -> Int:\n"
        "    var a = 0\n"
        "    var b = 1\n"
        "    var i = 0\n"
        "    while i < n:\n"
        "        let next = a + b\n"
        "        a = b\n"
        "        b = next\n"
        "        i += 1\n"
        "    return a\n"
        "\n"
        "fn main():\n"
        f"    for i in 0..{count}:\n"
        "        print(fibonacci(i))\n"
    )


def _sum_range(prompt: str) -> str:
    limit = _first_number(prompt, 10, maximum=100000)
    return (
        "fn main():\n"
        "    var total = 0\n"
        f"    for i in 1..{limit + 1}:\n"
        "        total += i\n"
        '    print("Sum: " + str(total))\n'
    )


def _times_table(prompt: str) -> str:
    factor = _first_number(prompt, 3, maximum=20)
    return (
        "fn main():\n"
        f"    for row in 1..{factor + 1}:\n"
        "        for col in 1..6:\n"
        '            print(str(row) + " x " + str(col) + " = " + str(row * col))\n'
    )


def _primes(prompt: str) -> str:
    limit = _first_number(prompt, 20, maximum=500)
    return (
        "fn is_prime(n: Int) -> Bool:\n"
        "    if n < 2:\n"
        "        return false\n"
        "    var d = 2\n"
        "    while d * d <= n:\n"
        "        if n % d == 0:\n"
        "            return false\n"
        "        d += 1\n"
        "    return true\n"
        "\n"
        "fn main():\n"
        f"    for n in 2..{limit + 1}:\n"
        "        if is_prime(n):\n"
        "            print(n)\n"
    )


def _temperature(prompt: str) -> str:
    value = _first_number(prompt, 100, minimum=0, maximum=10000)
    return (
        "fn to_fahrenheit(celsius: Float) -> Float:\n"
        "    return celsius * 9.0 / 5.0 + 32.0\n"
        "\n"
        "fn main():\n"
        f"    print(to_fahrenheit({value}.0))\n"
    )


def _echo(prompt: str) -> str:
    text = re.sub(r"\s+", " ", prompt).strip().replace('"', "'")[:120]
    return (
        "# Generated by whisper create\n"
        "fn main():\n"
        f'    print("Script for: {text}")\n'
    )


INTENTS: Dict[str, Tuple[str, Callable[[str], str]]] = {
    "greeting": ("A friendly greeting", _greeting),
    "countdown": ("Countdown loop", _countdown),
    "fizzbuzz": ("FizzBuzz", _fizzbuzz),
    "factorial": ("Recursive factorial", _factorial),
    "fibonacci": ("Fibonacci sequence", _fibonacci),
    "sum": ("Sum of a range", _sum_range),
    "table": ("Multiplication table", _times_table),
    "primes": ("Prime numbers", _primes),
    "temperature": ("Celsius to Fahrenheit", _temperature),
    "script": ("Echo script", _echo),
}

_KEYWORDS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("fizzbuzz", ("fizzbuzz", "fizz buzz", "fizz", "buzz")),
    ("factorial", ("factorial", "fact", "n!")),
    ("fibonacci", ("fibonacci", "fib ", "fibs")),
    ("temperature", ("celsius", "fahrenheit", "temperature", "convert degrees")),
    ("primes", ("prime", "primes")),
    ("countdown", ("countdown", "count down", "liftoff", "from 10 to 1")),
    ("table", ("times table", "multiplication", "table of")),
    ("sum", ("sum", "add up", "total of", "add the numbers")),
    ("greeting", ("hello", "greet", "hi ", "welcome")),
)


def classify(prompt: str) -> IntentMatch:
    """Score the request against the known intents (deterministic)."""
    if not isinstance(prompt, str):
        raise TypeError("prompt must be str")
    text = f" {prompt.lower().strip()} "
    best = IntentMatch("script", 0.1, {"prompt": prompt})
    for kind, keywords in _KEYWORDS:
        hits = sum(1 for keyword in keywords if keyword in text)
        if not hits:
            continue
        confidence = min(0.95, 0.55 + 0.15 * hits)
        if confidence > best.confidence:
            best = IntentMatch(kind, confidence, {"prompt": prompt})
    return best


# ------------------------------------------------------------------ validation
def _extract_code(text: str) -> str:
    match = _FENCE_RE.search(text)
    return (match.group(1) if match else text).strip() + "\n"


def validate_code(
    code: str,
    *,
    timeout: float = 60.0,
    whisper: Sequence[str] = (sys.executable, "-m", "whisper_lang.cli.main"),
) -> Tuple[bool, str]:
    """Run ``whisper check`` on ``code``; returns ``(ok, output)``."""
    if not code.strip():
        return False, "empty program"
    handle, name = tempfile.mkstemp(prefix="whisper-create-", suffix=".wh")
    try:
        with open(handle, "w", encoding="utf-8") as stream:
            stream.write(code)
        try:
            completed = subprocess.run(
                [*whisper, "check", name],
                cwd=str(_REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except FileNotFoundError as exc:
            return False, f"whisper command unavailable: {exc}"
        except subprocess.TimeoutExpired:
            return False, f"check timed out after {timeout}s"
        output = ((completed.stdout or "") + (completed.stderr or "")).strip()
        return completed.returncode == 0, output
    finally:
        try:
            Path(name).unlink()
        except OSError:
            pass


class ScriptBuilder:
    """Turns a request into a validated Whisper program.

    Parameters
    ----------
    provider:
        Optional ``callable(prompt) -> str`` returning candidate code.  Its
        output is accepted only if it passes :func:`validate_code`; otherwise
        the template is used and the rejection is recorded in the notes.
    validator:
        Replacement for :func:`validate_code`, for fast tests.
    """

    def __init__(
        self,
        provider: Optional[Callable[[str], str]] = None,
        *,
        validator: Optional[Callable[[str], Tuple[bool, str]]] = None,
    ) -> None:
        self.provider = provider
        self.validator = validator or validate_code

    def build(self, prompt: str, *, use_provider: bool = True) -> GeneratedScript:
        if not isinstance(prompt, str):
            raise TypeError("prompt must be str")
        if not prompt.strip():
            raise ValueError("prompt must not be empty")
        match = classify(prompt)
        title, template = INTENTS[match.kind]
        notes = ""
        if use_provider and self.provider is not None:
            try:
                candidate = _extract_code(str(self.provider(prompt)))
            except Exception as exc:  # provider trouble never blocks generation
                notes = f"provider failed: {exc}"
                candidate = ""
            if candidate:
                ok, output = self.validator(candidate)
                if ok:
                    return GeneratedScript(candidate, match.kind, title,
                                           match.confidence, "provider", notes)
                notes = f"provider code rejected: {output.strip()[:160]}"
        code = template(prompt)
        ok, output = self.validator(code)
        if not ok:
            raise RuntimeError(f"built-in template failed validation: {output}")
        return GeneratedScript(code, match.kind, title, match.confidence,
                               "template", notes)

    def write(
        self,
        prompt: str,
        destination: Path | str,
        *,
        force: bool = False,
        use_provider: bool = True,
    ) -> Path:
        path = Path(destination)
        if path.exists() and not force:
            raise FileExistsError(f"refusing to overwrite {path} (use --force)")
        script = self.build(prompt, use_provider=use_provider)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(script.code, encoding="utf-8")
        return path


def generate(prompt: str, **kwargs: Any) -> GeneratedScript:
    """One-shot generation helper."""
    return ScriptBuilder(kwargs.pop("provider", None),
                         validator=kwargs.pop("validator", None)).build(prompt)


def _default_filename(script: GeneratedScript) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", script.intent.lower()).strip("_") or "script"
    return f"{slug}.wh"


def demo() -> int:
    """Build every intent and validate each program with the real checker."""
    builder = ScriptBuilder()
    requests = {
        "greeting": "say hello",
        "countdown": "countdown from 5",
        "fizzbuzz": "write fizzbuzz",
        "factorial": "compute factorial of 6",
        "fibonacci": "print the fibonacci sequence",
        "sum": "sum the numbers 1 to 10",
        "table": "multiplication table of 3",
        "primes": "list primes below 20",
        "temperature": "convert 100 celsius",
        "script": "anything else",
    }
    for kind, request in requests.items():
        script = builder.build(request, use_provider=False)
        ok, output = validate_code(script.code)
        print(f"{kind:12} validated={ok} {output.strip()[:40]}")
        if not ok:
            print(f"checker output: {output}", file=sys.stderr)
            return 1
        if script.intent != kind:
            print(f"unexpected intent {script.intent} for {request!r}", file=sys.stderr)
            return 1
    print("generated and validated", len(requests), "programs")
    print(PASS_TOKEN)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``whisper create "make a countdown from 5" -o countdown.wh``."""
    args = list(sys.argv[1:] if argv is None else argv)
    out: Optional[str] = None
    force = False
    show = False
    prompt_parts: List[str] = []
    index = 0
    while index < len(args):
        item = args[index]
        if item in ("-o", "--out", "--output"):
            index += 1
            if index >= len(args):
                print("error: -o needs a path", file=sys.stderr)
                return 2
            out = args[index]
        elif item in ("-f", "--force"):
            force = True
        elif item in ("--stdout", "-p"):
            show = True
        elif item in ("-h", "--help"):
            print('usage: whisper create "request" [-o out.wh] [--force] [--stdout]')
            return 0
        else:
            prompt_parts.append(item)
        index += 1
    prompt = " ".join(prompt_parts).strip()
    if not prompt:
        print('error: no request given (try: whisper create "hello world")',
              file=sys.stderr)
        return 2
    builder = ScriptBuilder()
    script = builder.build(prompt)
    if show and out is None:
        print(script.code, end="")
        return 0
    destination = Path(out or _default_filename(script))
    try:
        written = builder.write(prompt, destination, force=force)
    except FileExistsError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"created {written} ({script.summary()})")
    return 0


if __name__ == "__main__":
    raise SystemExit(demo() if len(sys.argv) == 1 else main())
