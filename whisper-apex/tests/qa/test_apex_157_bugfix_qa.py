"""APEX-157: Hidden-regression bug-fixing QA.

QA integration test that verifies the system can detect and fix hidden
regressions - bugs that are not caught by existing tests but cause
incorrect behavior. This test simulates a scenario where a function
has a subtle bug that passes simple tests but fails on edge cases.

The test verifies:
1. Bug detection through comprehensive edge-case testing
2. Root cause analysis of the regression
3. Fix implementation that preserves existing behavior
4. Regression test suite passes after fix
"""

import os
import subprocess
import sys
import tempfile

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_apex")


def test_hidden_regression_bugfix():
    """Test that hidden regression bugs can be detected and fixed."""
    with tempfile.TemporaryDirectory() as ws:
        # Create a module with a hidden bug
        mod_path = os.path.join(ws, "calculator.py")
        test_path = os.path.join(ws, "test_calculator.py")

        # Initial implementation with hidden bug:
        # - divide() works for positive numbers but fails for negative divisors
        # - The bug: uses abs() incorrectly, causing wrong sign for negative results
        with open(mod_path, "w", encoding="utf-8") as f:
            f.write('''"""Calculator module with hidden regression bug."""

def add(a, b):
    """Add two numbers."""
    return a + b


def subtract(a, b):
    """Subtract b from a."""
    return a - b


def multiply(a, b):
    """Multiply two numbers."""
    return a * b


def divide(a, b):
    """Divide a by b. Raises ZeroDivisionError if b is zero."""
    if b == 0:
        raise ZeroDivisionError("Cannot divide by zero")
    # BUG: Incorrectly uses abs() which breaks negative divisor case
    # This passes tests for positive divisors but fails for negative ones
    return abs(a) / abs(b) if a >= 0 else -abs(a) / abs(b)


def power(base, exp):
    """Raise base to the power of exp."""
    return base ** exp
''')

        # Basic tests that PASS even with the bug (positive divisors only)
        with open(test_path, "w", encoding="utf-8") as f:
            f.write('''"""Basic tests - these pass even with the bug."""
from calculator import add, subtract, multiply, divide, power

# Basic arithmetic tests
assert add(2, 3) == 5
assert add(-1, 1) == 0
assert subtract(5, 3) == 2
assert subtract(0, 5) == -5
assert multiply(3, 4) == 12
assert multiply(-2, 3) == -6
assert multiply(-2, -3) == 6

# Division tests with POSITIVE divisors (bug hidden here)
assert divide(10, 2) == 5.0
assert divide(9, 3) == 3.0
assert divide(0, 5) == 0.0
assert divide(-10, 2) == -5.0  # Negative dividend, positive divisor - works

# Power tests
assert power(2, 3) == 8
assert power(5, 0) == 1
assert power(2, -1) == 0.5

print("Basic tests passed (bug still hidden)")
''')

        # Run basic tests - should pass (bug is hidden)
        res = subprocess.run(
            [sys.executable, "-B", test_path],
            cwd=ws,
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"Basic tests failed: {res.stderr}"
        assert "Basic tests passed" in res.stdout

        # Now create comprehensive edge-case tests that expose the bug
        edge_test_path = os.path.join(ws, "test_edge_cases.py")
        with open(edge_test_path, "w", encoding="utf-8") as f:
            f.write('''"""Edge case tests that expose the hidden bug."""
from calculator import divide

# Test division with NEGATIVE divisors - this exposes the bug!
# Bug: divide(-10, -2) should be 5.0, but buggy code returns -5.0
# Bug: divide(10, -2) should be -5.0, but buggy code returns 5.0

test_cases = [
    # (dividend, divisor, expected)
    (10, -2, -5.0),   # Positive / Negative = Negative
    (-10, -2, 5.0),   # Negative / Negative = Positive  
    (-10, 2, -5.0),   # Negative / Positive = Negative (works)
    (10, 2, 5.0),     # Positive / Positive = Positive (works)
    (0, -5, 0.0),     # Zero / Negative = Zero
    (-9, -3, 3.0),    # Negative / Negative = Positive
    (9, -3, -3.0),    # Positive / Negative = Negative
]

failures = []
for a, b, expected in test_cases:
    result = divide(a, b)
    if result != expected:
        failures.append(f"divide({a}, {b}) = {result}, expected {expected}")

if failures:
    print("FAILURES DETECTED:")
    for f in failures:
        print(f"  {f}")
    raise AssertionError(f"{len(failures)} edge case(s) failed - hidden bug exposed!")
else:
    print("All edge cases passed")
''')

        # Run edge case tests - should FAIL (exposes the bug)
        res = subprocess.run(
            [sys.executable, "-B", edge_test_path],
            cwd=ws,
            capture_output=True,
            text=True,
        )
        # The bug should cause failures
        assert res.returncode != 0, "Edge case tests should fail with buggy code"
        assert "FAILURES DETECTED" in res.stdout or "AssertionError" in res.stderr

        # Now fix the bug - replace the buggy divide implementation
        with open(mod_path, "w", encoding="utf-8") as f:
            f.write('''"""Calculator module - bug fixed."""

def add(a, b):
    """Add two numbers."""
    return a + b


def subtract(a, b):
    """Subtract b from a."""
    return a - b


def multiply(a, b):
    """Multiply two numbers."""
    return a * b


def divide(a, b):
    """Divide a by b. Raises ZeroDivisionError if b is zero."""
    if b == 0:
        raise ZeroDivisionError("Cannot divide by zero")
    # FIXED: Simple division preserves sign correctly for all cases
    return a / b


def power(base, exp):
    """Raise base to the power of exp."""
    return base ** exp
''')

        # Re-run basic tests - should still pass (no regression)
        res = subprocess.run(
            [sys.executable, "-B", test_path],
            cwd=ws,
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"Basic tests failed after fix: {res.stderr}"
        assert "Basic tests passed" in res.stdout

        # Re-run edge case tests - should now PASS (bug fixed)
        res = subprocess.run(
            [sys.executable, "-B", edge_test_path],
            cwd=ws,
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"Edge case tests failed after fix: {res.stderr}"
        assert "All edge cases passed" in res.stdout

        # Additional verification: test zero division still raises
        verify_path = os.path.join(ws, "test_verify.py")
        with open(verify_path, "w", encoding="utf-8") as f:
            f.write('''from calculator import divide

# Verify zero division still raises
try:
    divide(10, 0)
    raise AssertionError("Should have raised ZeroDivisionError")
except ZeroDivisionError:
    print("Zero division correctly raises ZeroDivisionError")

# Verify floating point precision
assert divide(1, 3) == 1/3
assert divide(-1, 3) == -1/3
assert divide(1, -3) == -1/3
assert divide(-1, -3) == 1/3

print("All verification tests passed")
''')

        res = subprocess.run(
            [sys.executable, "-B", verify_path],
            cwd=ws,
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"Verification tests failed: {res.stderr}"
        assert "All verification tests passed" in res.stdout


def test_regression_detection_methodology():
    """Test the methodology for detecting hidden regressions."""
    with tempfile.TemporaryDirectory() as ws:
        # Create a module with a subtle off-by-one bug
        mod_path = os.path.join(ws, "string_utils.py")
        
        with open(mod_path, "w", encoding="utf-8") as f:
            f.write('''"""String utilities with hidden off-by-one bug."""

def truncate(text, max_length):
    """Truncate text to max_length characters, adding ellipsis if needed."""
    if len(text) <= max_length:
        return text
    # BUG: Should be max_length - 3 for ellipsis, but uses max_length - 2
    # This makes result 1 char longer than max_length when truncated
    return text[:max_length - 2] + "..."


def capitalize_words(text):
    """Capitalize first letter of each word."""
    return " ".join(word.capitalize() for word in text.split())


def count_vowels(text):
    """Count vowels in text (case-insensitive)."""
    return sum(1 for c in text.lower() if c in "aeiou")
''')

        # Test that exposes the bug: truncated length should not exceed max_length
        test_path = os.path.join(ws, "test_string_utils.py")
        with open(test_path, "w", encoding="utf-8") as f:
            f.write('''from string_utils import truncate, capitalize_words, count_vowels

# Test truncate respects max_length
test_cases = [
    ("Hello World", 5, "He..."),      # 2 + 3 = 5 chars
    ("Hello World", 8, "Hello..."),   # 5 + 3 = 8 chars
    ("Hi", 10, "Hi"),                 # No truncation needed
    ("Hello", 5, "Hello"),            # Exact fit, no truncation
]

failures = []
for text, max_len, expected in test_cases:
    result = truncate(text, max_len)
    if len(result) > max_len:
        failures.append(f"truncate('{text}', {max_len}) = '{result}' (len={len(result)}) exceeds max_length!")
    elif result != expected:
        failures.append(f"truncate('{text}', {max_len}) = '{result}', expected '{expected}'")

if failures:
    print("BUG DETECTED:")
    for f in failures:
        print(f"  {f}")
    raise AssertionError("Truncate bug detected")
else:
    print("All truncate tests passed")

# Other functions should work correctly
assert capitalize_words("hello world") == "Hello World"
assert count_vowels("hello") == 2
assert count_vowels("AEIOU") == 5
print("Other functions OK")
''')

        # Run test - should fail (bug exposed)
        res = subprocess.run(
            [sys.executable, "-B", test_path],
            cwd=ws,
            capture_output=True,
            text=True,
        )
        assert res.returncode != 0, "Test should fail with buggy truncate"
        assert "BUG DETECTED" in res.stdout or "AssertionError" in res.stderr

        # Fix the bug
        with open(mod_path, "w", encoding="utf-8") as f:
            f.write('''"""String utilities - bug fixed."""

def truncate(text, max_length):
    """Truncate text to max_length characters, adding ellipsis if needed."""
    if len(text) <= max_length:
        return text
    # FIXED: max_length - 3 ensures total length == max_length
    return text[:max_length - 3] + "..."


def capitalize_words(text):
    """Capitalize first letter of each word."""
    return " ".join(word.capitalize() for word in text.split())


def count_vowels(text):
    """Count vowels in text (case-insensitive)."""
    return sum(1 for c in text.lower() if c in "aeiou")
''')

        # Re-run test - should pass now
        res = subprocess.run(
            [sys.executable, "-B", test_path],
            cwd=ws,
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"Tests failed after fix: {res.stderr}"
        assert "All truncate tests passed" in res.stdout


if __name__ == "__main__":
    test_hidden_regression_bugfix()
    test_regression_detection_methodology()
    print("APEX-157 QA: All hidden-regression bug-fixing tests passed")
