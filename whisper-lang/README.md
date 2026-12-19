# Whisper Language

Whisper is an experimental programming language with `.wh` source files, a
standalone Python-hosted command line, a Rust core workspace, and optional
editor integrations. This guide describes commands that are present in this
repository today. The standalone interpreter and Python builder support a
deliberately smaller language subset than the Rust parser and IDE roadmap.

## Quick start

Use Python 3.10 or newer. From the repository directory (`whisper_lang/` in
this checkout), run the CLI as a module; a package installation is not needed:

```console
python -m whisper_lang.cli.main --version
```

Create `hello.wh`:

```whisper
let answer = 6 * 7
print("Hello from Whisper")
print(answer)
```

Check and run it, then build a standalone Python script:

```console
python -m whisper_lang.cli.main check hello.wh
python -m whisper_lang.cli.main run hello.wh
python -m whisper_lang.cli.main build hello.wh --output hello.py
python hello.py
```

The subset interpreter supports flat assignments, expressions, `print`,
assertions, and related simple statements. `build` emits Python for that same
supported subset. It is not a native executable compiler. Unsupported block
constructs are reported instead of silently interpreted.

## Everyday commands

```console
python -m whisper_lang.cli.main --help
python -m whisper_lang.cli.main check path/to/program.wh
python -m whisper_lang.cli.main run path/to/program.wh
python -m whisper_lang.cli.main build path/to/program.wh --output build/program.py
python -m whisper_lang.cli.main test path/to/tests
python -m whisper_lang.cli.main fmt path/to/program.wh --check
python -m whisper_lang.cli.main lint path/to/program.wh
```

`test` discovers Whisper test programs and uses their `assert` statements as
the pass condition. `fmt --check` reports whether formatting would change a
file without writing it. Run commands from this repository directory so Python
can import the local `whisper_lang` package. The CLI can also be invoked
directly with `python whisper_lang/cli/main.py ...` from this directory.

## Rust core

The Rust workspace is under `whisper_core/`. Install a current stable Rust
toolchain, then run:

```console
cargo test --release --manifest-path whisper_core/Cargo.toml
cargo build --release --manifest-path whisper_core/Cargo.toml --bin whisper_core_cli
```

The Rust core exposes parser, analysis, runtime, and CLI components. Its
coverage is evolving independently from the Python subset CLI; verify a
specific feature in the relevant command or test before relying on it.

## Tests

From this directory, the Python suite can be run with:

```console
python -m pytest -q
```

The README quick-start integration check is also runnable on its own:

```console
python tests/v10/test_whisp_706_readme.py
```

It creates a small `.wh` program, invokes the actual check/run/build CLI
commands, executes the generated Python, and checks the examples documented
above.

## Compile and startup benchmark

Run five measured repetitions and write a JSON report:

```console
python benchmarks/whisper_v1_startup_bench.py --repeats 5 --out benchmarks/whisper_v1_startup_report.json
```

The benchmark checks that the built sample runs and prints the expected
checksum value before publishing measurements. On the Windows/Python 3.12.10
host used for the checked-in report, the five-run medians were:

| Measurement | Median |
| --- | ---: |
| Whisper CLI build process | 93.7535 ms |
| Whisper CLI `--version` startup | 88.4504 ms |
| Generated Python program startup | 27.6855 ms |

These figures are one machine's observation, not performance guarantees. The
build-process measurement includes Python startup and CLI dispatch; the
generated program starts in a fresh Python process. The current `build`
backend emits Python, so these numbers do not represent native Rust compile
time. Full samples and environment metadata are in
[`benchmarks/whisper_v1_startup_report.json`](benchmarks/whisper_v1_startup_report.json).

## Project layout

- `whisper_lang/` — Python-hosted CLI, frontend, runtime, language tools, and
  editor protocol support.
- `whisper_core/` — Rust workspace member.
- `examples/` — `.wh` programs and demonstrations.
- `tests/` — Python and Rust conformance and integration tests.
- `benchmarks/` — reproducible performance scripts and reports.
- `docs/` — language, tooling, and design guides.

Whisper's goal is to make simple programs approachable while keeping unsupported
or dangerous operations explicit. Contributions should add executable tests
for the behavior they document.
