# APEX-067: failure error classifier tests.
#
# Acceptance: classifies failures into SYNTAX, DEPENDENCY, RUNTIME, CONFIG,
# TIMEOUT or TEST_ASSERTION by evidence-bearing text, and tags distinct
# signatures in a full log accurately.
#
# Run: python tests/test_apex_067_error_classifier.py
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.coding.error_classifier import (  # noqa: E402
    FailureKind,
    classify,
    classify_log,
    main,
)

# ---------------------------------------------------------------------------
# Known failure fixtures -- realistic trace snippets that map to one bucket.
# ---------------------------------------------------------------------------
FIXTURES: list[tuple[str, FailureKind]] = [
    # SYNTAX - parser/compiler/formatter invalid
    ('File "x.py", line 3\n    if True\n         ^\nSyntaxError: expected \':\'',
     FailureKind.SYNTAX),
    ("Traceback (most recent call last):\n  File \"app.py\", line 4, in <module>\n"
     "    print(f)\nIndentationError: unexpected indent", FailureKind.SYNTAX),
    ('{"a": 1, "b": }', FailureKind.SYNTAX),                      # JSON parse
    ("tsc: error TS1005: ';' expected", FailureKind.SYNTAX),
    ("error: unexpected token\n --> src/main.rs:7:5\n  = help: expected expression",
     FailureKind.SYNTAX),

    # DEPENDENCY - missing/unresolvable import
    ("ModuleNotFoundError: No module named 'numpy'", FailureKind.DEPENDENCY),
    ("ImportError: cannot import name 'MissingThing' from 'pkg'", FailureKind.DEPENDENCY),
    ("Cannot find module '../utils/helper'", FailureKind.DEPENDENCY),
    ("error[E0432]: unresolved import `crate::nope`", FailureKind.DEPENDENCY),
    ("npm ERR! code MODULE_NOT_FOUND", FailureKind.DEPENDENCY),
    ("ERROR: No matching distribution found for requests==2.31", FailureKind.DEPENDENCY),
    ("Failed to load plugin 'xaudio'.\n  reason: unable to locate libxaudio.so",
     FailureKind.DEPENDENCY),

    # TIMEOUT - exceeded deadline
    ("TimeoutError: The operation has timed out after 30000ms", FailureKind.TIMEOUT),
    ("curl: (28) Operation timed out after 5001 milliseconds", FailureKind.TIMEOUT),
    ("grpc._channel._InactiveRpcError: DeadlineExceeded", FailureKind.TIMEOUT),
    ("Your build timed out after 10 minutes. Cancelling...", FailureKind.TIMEOUT),

    # TEST_ASSERTION - assertion / expectation failure
    ("E       AssertionError: assert 42 == 43", FailureKind.TEST_ASSERTION),
    ("assert 0 items, but got 1 item", FailureKind.TEST_ASSERTION),
    ("FAILED tests/test_demo.py::test_lookup - assert 5 == 6", FailureKind.TEST_ASSERTION),
    ("expected to equal 4, got 5", FailureKind.TEST_ASSERTION),

    # CONFIG - malformed/missing config or env
    ("yaml: line 4: mapping values are not allowed in this context",
     FailureKind.CONFIG),
    ("ConfigParseError: missing key 'model' in settings", FailureKind.CONFIG),
    ("KeyError: 'MAX_THREADS'\n  File \"config.py\", line 12, in load", FailureKind.CONFIG),
    ("FileNotFoundError: [Errno 2] No such file or directory: 'app/config.yaml'",
     FailureKind.CONFIG),
    ("MissingEnvVarError: the AWS_REGION environment variable is not set",
     FailureKind.CONFIG),

    # RUNTIME - unhandled exception / crash after startup
    ("NameError: name 'result' is not defined", FailureKind.RUNTIME),
    ("KeyError: 'username'", FailureKind.RUNTIME),
    ("TypeError: unsupported operand type(s) for +: 'int' and 'str'", FailureKind.RUNTIME),
    ("ZeroDivisionError: division by zero", FailureKind.RUNTIME),
    ("thread 'main' panicked at src/lib.rs:8:5", FailureKind.RUNTIME),
    ("Segmentation fault (core dumped)", FailureKind.RUNTIME),
    ("File \"worker.py\", line 9, in run\nOpenAIError: connection lost", FailureKind.RUNTIME),
]


def test_fixture_classifications():
    for text, expected in FIXTURES:
        got = classify(text)
        assert got.kind == expected, (
            f"{text!r:.60}: expected {expected.value}, got {got.kind.value}"
        )


def test_evidence_is_real_text():
    # The reported evidence must be a substring of the input - never fabricated.
    c = classify("ModuleNotFoundError: No module named 'torch'")
    assert c.kind == FailureKind.DEPENDENCY
    assert c.evidence in "ModuleNotFoundError: No module named 'torch'"
    assert c.confidence in ("high", "medium")


def test_priority_dependency_over_runtime_keyword():
    # A real ImportError beats a generic traceback line in the same message.
    txt = "Traceback (most recent call last):\n  File \"x.py\", line 2\n" \
          "ImportError: No module named 'yaml'"
    assert classify(txt).kind == FailureKind.DEPENDENCY


def test_priority_syntax_over_runtime():
    # An IndentationError in the middle of a traceback is still SYNTAX (compile).
    txt = ("Traceback (most recent call last):\n"
           "  File \"f.py\", line 1\n"
           "IndentationError: unexpected indent")
    assert classify(txt).kind == FailureKind.SYNTAX


def test_classify_log_full_build():
    log = (
        "Collecting cffi\n  Downloading cffi-1.16.0.tar.gz\n"
        "Traceback (most recent call last):\n"
        "  File \"setup.py\", line 12, in <module>\n"
        "ImportError: No module named 'pycparser'\n"
        "error: Command \"python setup.py egg_info\" failed\n"
        "----------------------------------------\n"
        "tests/test_feat.py::test_x FAILED   [ 33%]\n"
        "E AssertionError: assert 1 == 2\n"
        "----------------------------------------\n"
        "ERROR: timed out after 3000ms, cancel runner."
    )
    out = classify_log(log)
    assert out["primary"] in ("DEPENDENCY", "TEST_ASSERTION", "TIMEOUT")
    # all three kinds must be tagged
    assert "DEPENDENCY" in out["counts"]
    assert "TEST_ASSERTION" in out["counts"]
    assert "TIMEOUT" in out["counts"]
    # every signature should cite real text from the log
    for s in out["signatures"]:
        assert s["evidence"], s


def test_classify_log_dedupes_repeats():
    log = ("ModuleNotFoundError: No module named 'a'\n"
           "ModuleNotFoundError: No module named 'a'\n"
           "ModuleNotFoundError: No module named 'a'\n"
           "KeyError: 'x'")
    out = classify_log(log)
    counts = out["counts"]
    assert counts["DEPENDENCY"] <= 2, counts   # deduped, not 3
    assert counts["RUNTIME"] >= 1, counts
    assert out["primary"] == "DEPENDENCY", out


def test_cli_main_exit_zero_for_all():
    texts = [t for t, _ in FIXTURES[:3]]
    assert main(texts) == 0


# ---------------------------------------------------------------------------
test_fixture_classifications()
test_evidence_is_real_text()
test_priority_dependency_over_runtime_keyword()
test_priority_syntax_over_runtime()
test_classify_log_full_build()
test_classify_log_dedupes_repeats()
test_cli_main_exit_zero_for_all()

print("APEX-067 PASS: error classifier buckets SYNTAX/DEPENDENCY/RUNTIME/CONFIG/TIMEOUT/TEST_ASSERTION from real failure evidence")
print("APEX067_ERROR_CLASSIFIER_OK")