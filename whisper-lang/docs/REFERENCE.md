# Whisper 0.1 alpha: language and standalone CLI reference

This is a reference to the **current executable Python toolchain**, not a promise
that every feature in the master blueprint is integrated. Source files use `.wh`.
The CLI is independent of `ide\`, Whisper APEX, ATLAS, and GPU services.

## Installation and invocation

Run these PowerShell commands from the checkout containing `whisper_lang\` and
`scripts\`. Python 3.11 or later is required for this documented path.

```powershell
$env:PYTHONPATH = (Get-Location).Path
python -m whisper_lang.cli.main --version
python -m whisper_lang.cli.main --help
```

The version command reports `whisper 0.1.0`. For a Windows user launcher:

```powershell
python .\scripts\install_whisper_cli.py --install --bin-dir .\.whisper-bin --no-path
.\.whisper-bin\whisper.cmd --version
```

The installer pins the Python executable and source checkout; both must remain
installed. Omit `--no-path` only when intentionally updating the user PATH, and
open a new terminal afterwards. This is not a self-contained native compiler
installation. No package-manager installation command is assumed.

The examples below use the module invocation so they also work without an
installed `whisper` launcher.

## Execution surfaces and compatibility

| Surface | Current contract |
| --- | --- |
| `cli.main` run/check/build | Flat statements and Pratt expressions; build emits a Python script. |
| `frontend.parser.parse_program` | A separate program AST for functions, imports, declarations and selected struct parsing. |
| `vm.interpreter.WhisperInterpreter` | Function calls and statement execution over that program AST; Python expression evaluation. |
| `runtime.pyimport.execute_wh_with_pyimport` | Imports Python modules, injects them into the function interpreter, and calls an entry function. |
| `sema\`, `ir\`, `codegen\` | Component APIs and tests; their existence does not establish an end-to-end native CLI pipeline. |

Do not assume programs accepted by one surface are accepted by all others.
`check` is not a complete static type, ownership, exhaustiveness, or safety proof.
Some block headers are check-clean but still rejected by `run` and `build`.
The program parser accepts top-level declarations/imports, not the CLI's
top-level `print` or `assert` statements. See `docs\SPEC.md` and
`WHISPER_LANG_BLUEPRINT.md` for historical/design material; their brace syntax,
comment forms, keyword lists and native-runtime claims do not override these
current executable contracts.

## Source text, comments and blocks

CLI files are decoded as UTF-8. The standalone lexer records one-based line and
column numbers, with zero-based half-open **Unicode code-point** offsets
`[start, end)`. JavaScript clients must translate those offsets to UTF-16 before
slicing strings.

Use `#` for line comments. Empty/comment-only lines do not alter indentation.
The lexer emits `INDENT`, `DEDENT`, `NEWLINE`, and `EOF`; indentation uses spaces,
and indentation tabs or inconsistent dedents fail. A final synthetic newline
may have an empty source range. Brackets suppress logical newlines. String
tokens retain their quotes and escapes; unclosed single-line strings fail.

The CLI additionally ignores whole lines beginning with `//`, but the lexer
does not implement `//` or `/* ... */` comments. Do not rely on block comments,
brace-delimited blocks, matched-bracket validation, exponent notation, hex
numbers, or multiline strings across all surfaces.

The lexer accepts Unicode alphabetic identifiers and digits/underscores in
identifier continuations. Declaration/function parsers impose narrower ASCII
name rules. Prefer ASCII identifiers for portable programs. Decimal integers
and decimal fractions work in the flat expression evaluator. Although the
lexer recognizes numeric underscores, the separate expression tokenizer does
not provide the same numeric-literal grammar.

The lexer's reserved words are:
`fn`, `let`, `mut`, `if`, `elif`, `else`, `while`, `for`, `in`, `return`,
`struct`, `enum`, `import`, `from`, `as`, `match`, `true`, `false`, `none`,
`and`, `or`, `not`, `break`, `continue`.
A token classification is not a guarantee of execution support.

## Flat statements

The CLI recognizes `let name = expression`, `mut name = expression`,
`var name = expression`, ordinary assignment, `print(expression)`,
`assert expression`, `exit(code)`, `return`, and bare expressions.
Annotations such as `let count: int = 3` are not enforced as static types.
`let` immutability is a language design intent, not enforced by this flat
runtime. Do not rely on compound assignment across the current CLI/parser
surfaces. Statements are line-oriented; indentation is not executable here.

### Arithmetic example

Save as `hello.wh`. `check` prints `OK`; `run` prints `14` and `Whisper`;
an emitted Python script produces the same output for this example.

```whisper
let answer = 2 + 3 * 4
assert answer == 14
print(answer)
print("Whisper")
```

```powershell
python -m whisper_lang.cli.main check .\hello.wh
python -m whisper_lang.cli.main run .\hello.wh
python -m whisper_lang.cli.main build .\hello.wh -o .\build\hello.py
python .\build\hello.py
```

### Expressions

The Pratt parser orders binary operators from lowest to highest:

| Operators | Associativity |
| --- | --- |
| `|>` | left; execution unsupported |
| `??` | right; run-only null coalescing |
| `or` | left |
| `and` | left |
| `== != < <= > >=` | left |
| `+ -` | left |
| `* / %` | left |
| `**` | right |

Parentheses group expressions. Unary `-` and `not` bind above the binary
operators. `true`, `false`, and `none` evaluate as Python boolean/null values.
`and`/`or` short-circuit and return operand values. Strings are supported by
the CLI's additional literal handling, not by the bare Pratt tokenizer.
General calls, indexing and attributes are not flat-runtime expression APIs.

The parser recognizes `!`, but the CLI evaluator does not implement it as
logical negation: use `not`. Do not infer complete expression-consumption
validation from a successful check. The emitter rejects `??` and `|>`.
Its literal rewriting is not quote-aware, and unary/power precedence can
differ from Python; avoid boolean/null words inside string literals when
building, use explicit parentheses, and test run/build equivalence for the
specific program rather than claiming general equivalence.

### Arguments and exit status

Save as `args.wh` and run with `run .\args.wh -- one two`. The output is `2`,
then `['one', 'two']`; the exit code is `3`.

```whisper
print(argc)
print(argv)
exit(3)
```

`argv` excludes the program name; `argc` is its length. `program_name` is
separate. `env` is an owned environment snapshot. The Python runtime API's
`RuntimeEnvironment.getenv(name)` returns `None` for absence and uses
case-insensitive names on Windows. Exiting preserves earlier printed output.
Exit codes must be integers from 0 through 255; booleans and out-of-range
values are invalid. `exit()` defaults to zero.

## Functions, Python interop and standard library

The function interpreter accepts `fn name(parameters) -> type:` headers with
four-space bodies, local declarations, return expressions and calls. Its
parameter/return annotations are not proof of native static typing.

The following program is for **the pyimport function API**, not `whisper run`.
Save it as `interop.wh`; the entry function returns `42.0`.

```whisper-pyimport
pyimport math as numbers
pyimport json
fn main():
    let data = json.loads("{\"value\": 81}")
    return numbers.sqrt(data["value"]) + 33
```

```powershell
python -c "from pathlib import Path; from whisper_lang.runtime.pyimport import execute_wh_with_pyimport; print(execute_wh_with_pyimport(Path('interop.wh').read_text(encoding='utf-8')))"
```

`pyimport module.name as alias` uses Python's import machinery. Without an alias,
the last dotted component becomes the binding. Python dependencies must be
available to the chosen interpreter; imports do not install packages.
Numbers, Unicode strings, booleans, nulls, lists, dictionaries and Python
objects cross this bridge directly. Calls, keyword arguments, attributes,
collection operations and real filesystem I/O use Python objects. Missing
modules and exceptions such as `ValueError`, `TypeError`, and
`json.JSONDecodeError` propagate with their actual diagnostics.

This interpreter is **not a sandbox**. Only execute trusted `.wh` programs;
Python imports/expressions can access the host process, files and network.
ATLAS/APEX modules are optional and may require a separately running service.

Whisper `import math as numbers` and `from math import sqrt` instead use the
allow-listed `stdlib.registry`, not arbitrary Python import fallback. Registry
aliases include `math`, `strings`, `collections`, `fs`, `json`, `http`, `time`,
`os`, `crypto`, `data_formats`, `assert_lib`, and `atlas`. Consult each module's
`EXPORTS` and tests for signatures; this is not an assurance every module is
accessible through the flat CLI.

The OS library exposes `Flag`, `parse_flags`, and `run_capture`. Flags use
explicit schemas with string/int/finite-float/bool types; unknown/abbreviated
flags and duplicate aliases fail. Boolean flags have `--no-name` variants.
`run_capture` takes an argv sequence, not shell text, and returns raw stdout,
stderr, exit status and duration. Launch/nonzero/timeout failures are explicit
when requested. On Windows, direct `.cmd`/`.bat` execution is rejected.
Timeout cleanup reaps the direct child, not an entire descendant process tree;
buffered capture is not an output-memory sandbox.

## Types, modules, ownership and asynchronous design

The semantic components cover symbol scopes, visibility, inference, traits,
unions, null safety, ownership/borrows, flow checks and scoped cleanup. The
intended surface includes primitive/compound types, generic functions,
`Option`/`Result`, exhaustive matching, references and async/channels.
These are **component-level or design surfaces**, not blanket guarantees for
the standalone CLI. In particular, a check-clean annotation or a semantic
driver's stage-name list does not establish that every pass actually ran.
Do not describe this alpha as a complete memory-safe native language, assume
automatic cross-module compilation, or publish async/native performance claims
from Python-subset execution.

Use `whisper_lang\sema\`, `whisper_lang\ir\`, `whisper_lang\codegen\`,
`whisper_lang\runtime\`, and their focused tests to identify exact component
contracts. Native Rust/WIR, LLVM and WebAssembly emitters are separate APIs;
`whisper build` does not currently connect them into a standalone `.exe`.

## CLI command reference

Replace `whisper` below with `python -m whisper_lang.cli.main` if no launcher is
installed. Paths are explicit; commands do not implicitly select a manifest's
entry file.

| Command | Arguments and behavior |
| --- | --- |
| `whisper --version` | Report version and exit. |
| `whisper run FILE [ARGS...]` | Run flat subset; optional leading `--` is removed before forwarding arguments. |
| `whisper build FILE [-o OUTPUT]` | Emit Python; default replaces `.wh` with `.py`; creates output parents. |
| `whisper check FILE` | Lex/check expressions; `OK` on success; diagnostics on stderr. |
| `whisper repl` | Persistent flat environment; EOF/interrupt exits; errors are displayed. |
| `whisper test [PATH]` | Default `.`; discovers `.wh` tests, including the annotated test-runner path when present. |
| `whisper fmt FILE [--check]` | Format in place, or nonzero when formatting differs; no full AST round-trip guarantee. |
| `whisper lint FILE` | Tab indentation is an error; trailing whitespace, long lines and TODO/FIXME are warnings. |
| `whisper pkg init [DIR]` | Default `.`; writes manifest and hello entry; use a fresh directory to avoid overwriting files. |
| `whisper pkg validate [DIR]` | Require package name/version/entry and an existing entry file. |
| `whisper new NAME [--kind console\|library] [--force]` | Scaffold sources, tests, manifest and README. |
| `whisper lsp` | Content-Length framed UTF-8 JSON-RPC over stdio; not line-delimited JSON. |

Success is normally `0`; execution/check/test errors are normally `1`;
argparse usage errors are `2`, and interruption at the CLI boundary is `130`.
Program-requested exit codes are preserved. Inspect exit status and both output
streams, not just a success-shaped line. Unhandled I/O or component exceptions
can still surface as Python tracebacks.

## Projects, formatting, tests and packages

Package names match `[a-z][a-z0-9_-]*`. A console scaffold has `src\main.wh`;
a library has `src\lib.wh`. `--force` overwrites scaffold-owned files, not
arbitrary extra project files. Avoid it unless that overwrite is intentional.

```powershell
python -m whisper_lang.cli.main new hello --kind console
python -m whisper_lang.cli.main pkg validate .\hello
python -m whisper_lang.cli.main check .\hello\src\main.wh
python -m whisper_lang.cli.main run .\hello\src\main.wh
python -m whisper_lang.cli.main test .\hello\tests
python -m whisper_lang.cli.main fmt .\hello\src\main.wh --check
python -m whisper_lang.cli.main lint .\hello\src\main.wh
python -m whisper_lang.cli.main build .\hello\src\main.wh -o .\hello\build\main.py
python .\hello\build\main.py
```

The manifest's `[package]` table includes `name`, `version`, and `entry`;
scaffolds also record `kind`. CLI `pkg` exposes only `init` and `validate`,
not install/publish/lock/registry subcommands. Additional package resolver,
checksum and archive APIs are separate components. Manifest validation does
not certify dependency integrity or native compilation.

Formatter output is line/block based; complex dedents and semantic preservation
need independent checks. Warning-only lint does not fail the command.
Assertions must check real program values. A passing test count is not a
substitute for checking emitted artifacts against changed inputs.

## LSP, debugger and optional IDE

The stdio LSP implements initialize/initialized, shutdown/exit and full-document
didOpen/didChange/didClose synchronization with published compiler diagnostics.
It advertises full sync and UTF-16 positions. Versions must increase; ranged
incremental edits are not supported by this contract. Content-Length counts
UTF-8 bytes. Unknown requests return method-not-found; do not assume completion,
hover or definition support merely because an IDE button exists.

Debugger component APIs are separate from this CLI: `debug` is not an exposed
subcommand. Always verify the actual debugger bridge and paused state before
showing local variables, frames or step results.

The optional IDE must invoke the same external compiler/LSP, never a private
copy. `ide\js\highlight.js` renders compiler tokens with HTML escaping and
Unicode span translation. `ide\js\settings.js` persists validated settings,
including the external executable path, and constructs literal argv paths.
Browser storage access/quota/corruption errors are visible. Node file storage
uses atomic replacement; simultaneous writers are last-write-wins.
Windows terminal `.cmd` launchers are not directly compatible with every
argv-only bridge: hosts can invoke Python with `-m whisper_lang.cli.main`
instead. Configure the appropriate external host, rather than treating a
shell command string as an executable filename.

APEX assistance is optional. Offline AI must not disable normal editing or
standalone builds. Never transmit project source automatically; require user
approval and a configured trusted endpoint. AI edits require review before
applying changes; generated suggestions are not verified compiler results.

## Validation and performance

`tests\qa\test_whisp_172_reference.py` executes the examples and project workflow,
checks documented CLI syntax against real command help, and tests error status.
Run it with `python -m pytest tests\qa\test_whisp_172_reference.py -q`.

`benchmarks\whisp_compile_bench.py` records raw `perf_counter_ns` samples,
warmups, median/mean/p95 and source/artifact hashes for actual frontend and CLI
API calls. Its inclusive measurements are not additive and do not measure
isolated ownership passes, native code generation, linking or GPU inference.
Compare only equivalent, verified workloads and label Python-subset artifacts
honestly. Alpha release qualification must separately report unsupported
features and failing gates instead of converting them into successes.
