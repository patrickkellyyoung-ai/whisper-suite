# Python to Whisper: a ten-minute executable cheat sheet

Start from the **current standalone interpreter subset**, not an assumed complete
Python translation. Every `.wh` block below runs through the real CLI. Save one
block as `lesson.wh` and run it from the `whisper_lang` project directory:

```powershell
python -m whisper_lang.cli.main run lesson.wh
python -m whisper_lang.cli.main learn --all
```

The CLI calls `main()` and prints its return value. The second command executes
the guided tutorial without waiting for terminal input. An IDE is optional.

| Python habit | Executable Whisper counterpart |
| --- | --- |
| `def main():` | `fn main():` |
| `answer = expression` | `let answer = expression` |
| A value that will change | `var name = expression`, then assignment |
| `return expression` | Same spelling inside a function |
| `# comment` | Same comment spelling |
| Installed Python module | `pyimport module`, optionally `as alias` |

These examples deliberately use indentation syntax. The current frontend stores
expression text for a Python-backed interpreter; successful execution here does
not prove a construct is accepted by every native, JavaScript or WASM backend.

## 1. Values and arithmetic

Python's precedence intuition applies: multiplication before addition.
Expected return value: `42`.

```wh
fn main():
    return 6 * 7
```

## 2. Bind a string

Use `let` for a value that does not need reassignment. Concatenation works with
strings. Expected return value: `Hello, Whisper`.

```wh
fn main():
    let name = "Whisper"
    return "Hello, " + name
```

## 3. Update a value

`var` communicates mutability. Use the verified `+=` or a normal assignment.
Do not assume every Python compound operator is implemented by the interpreter.
Expected return value: `9`.

```wh
fn main():
    var count = 1
    count += 2
    count = count * 3
    return count
```

## 4. Call another function

Parameters and return values work without an IDE. The guide does not imply that
omitting annotations gives identical type-checking guarantees in all backends.
Expected return value: `42`.

```wh
fn add(left, right):
    return left + right

fn main():
    return add(20, 22)
```

## 5. Compare values

Comparisons combine with `and`, `or` and `not`. Expected interpreter return value:
the boolean `True`, not the string `"True"` or the integer `1`.

```wh
fn main():
    return (2 < 3) and not (5 < 4)
```

## 6. Read a list

The Python-backed interpreter accepts this list literal and indexed lookup.
This is an interpreter recipe, not a guarantee about native list code generation.
Expected return value: `20`.

```wh
fn main():
    let values = [10, 20, 30]
    return values[1]
```

## 7. Read a dictionary

Use explicit keys. Missing keys raise an error; they do not silently return an
empty successful value. Expected return value: `Whisper`.

```wh
fn main():
    let record = {"language": "Whisper", "revision": 1}
    return record["language"]
```

## 8. Reuse a Python module

`pyimport` uses the installed Python environment and the actual interop bridge.
It is not a promise that an arbitrary Python dependency can be compiled into a
zero-Python native executable. Expected return value: the float `12.0`.

```wh
pyimport math as numbers

fn main():
    return numbers.sqrt(144)
```

## What not to copy blindly

The program frontend and the Python-backed expression evaluator have different
jobs. Python control-flow statements, classes, decorators, `async def`, arbitrary
top-level statements and all of Python's import forms are **not** established by
these recipes. A construct supported by a separate Rust parser or newer component
is not automatically wired into the standalone CLI. Check the backend you use.

Keep code inside `fn main():` for these examples. Missing `main`, unknown names,
missing Python modules and invalid expressions require
real diagnostics; do not report them as successful execution.

The existing `pyimport` interpreter is not a sandbox for hostile code. Run only
code you trust, under your own account, with explicit filesystem/network access.
For owned automation tasks see `AUTOMATION.md`: preview first, require approval
where appropriate and use an external schedule instead of an unbounded busy loop.

## Verify rather than assume

Run `python -m pytest tests\v10\test_whisp_703_from_python.py -q` to execute every
block through both the actual interop interpreter and the actual standalone CLI.
The tests compare real return values and types and verify an unknown-name failure.
This guide contains no invented benchmark, external-service result or installation
claim.
