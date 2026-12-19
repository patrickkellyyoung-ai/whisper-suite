# Rust/Go to Whisper: verified native compilation

Whisper's current native backend translates supported `.wh` programs into Rust
and invokes the existing linker pipeline. It is not a Rust or Go source importer,
and not every interpreter or Python-interop construct has a native translation.
The examples in this guide are individually compiled and executed in tests.

## Build a real native program

From the `whisper_lang` project directory, save the first example as `answer.wh`:

```powershell
python -m whisper_lang.cli.main build answer.wh --native --release -o answer.exe
.\answer.exe
```

Building requires the standalone Python toolchain, `rustc`, and a linker/system
libraries compatible with the target (MSVC tools on Windows for the MSVC target).
These dependency-free examples do not require downloading Cargo packages.
After building, the executable does not invoke Python or load `.wh` source.
OS-provided runtime libraries are still normal native dependencies.

Expected stdout: `42` followed by a newline.

```wh
fn main():
    let answer = 6 * 7
    print(answer)
```

## Familiar constructs, different spelling

| Rust / Go concept | Verified Whisper native form |
| --- | --- |
| `fn` / `func` | `fn name(...):` with indentation |
| Function parameters | `name: Int` |
| Integer return type | `-> Int` |
| Local value | `let name = expression` |
| Mutable local | `var name: Int = expression` |
| Update | `name += expression` |
| Half-open numeric loop | `for i in 0..5:` |
| Console output | `print(expression)` |

`Int` maps to the current backend's signed 64-bit integer type. Do not assume
Go's platform-dependent `int`, Rust's `usize`, or arbitrary precision arithmetic.
Avoid depending on overflow behavior across debug/release builds.

## Functions with typed parameters

Expected stdout: `42` followed by a newline.

```wh
fn add(left: Int, right: Int) -> Int:
    return left + right

fn main():
    let result = add(20, 22)
    print(result)
```

Keep function and field names compatible with the backend. A source program that
passes the Python-backed interpreter is not proof that Rust emission accepts it.
Compiler failures must remain failures, not a fallback artifact with a success
label.

## Mutable state and bounded loops

This range visits `0, 1, 2, 3, 4`, not `5`. Expected stdout: `10` and a newline.
Use bounded work in starter programs rather than launching an unattended daemon.

```wh
fn main():
    var total: Int = 0
    for i in 0..5:
        total += i
    print(total)
```

## Target configuration is not a completed cross-build

`whisper_lang.codegen.target_matrix` reuses the shared target registry to generate
Windows, Linux, macOS and `wasm32` plans for backend-generated Rust source:

```powershell
python -m whisper_lang.codegen.target_matrix generated.rs --output-dir build --target windows --verify-rustc
```

The compiler-supported target list is not the installed-target-library list.
Cross-compiling still requires the corresponding standard library, linker and
system libraries. WASM additionally needs meaningful exported functions and a
runtime/browser host; a matrix entry is not evidence that a browser app works.
The matrix generator does not install toolchains or execute build commands.

## Measure what was actually built

```powershell
python -m whisper_lang.tools.size_report answer.exe --json
python benchmarks\ship_size_bench.py answer.wh --work-dir build\measure --output build\native-report.json --runs 5
```

The size analyzer reports measured physical bytes and validated PE section
contributions. Headers, padding and overlay bytes are not automatically "waste."
For ELF/WASM it currently labels total-only analysis, not invented sections.

The benchmark performs a real native build and checks each subprocess exit and
stdout. Its fresh-process timing includes spawn, program execution and capture.
It does not flush OS caches and therefore does not establish a cold-page-cache
startup guarantee. Reports carry actual source/binary hashes and sample timings;
this guide publishes no machine-independent performance claim.

## Interop and assets: do not overstate portability

`pyimport` is an interpreter bridge, not automatic embedding of arbitrary Python
packages into `.exe`. Validate the specific native backend operation you use.
The WEMB1 asset component creates deterministic bundles with CRC checks and optional
compression. Its native round-trip test embeds bundle bytes with Rust
`include_bytes!`; this does not establish automatic source-level asset-hook wiring.
Treat those backend boundaries explicitly rather than hiding an external file
dependency.

## Verification and failure cases

Run `python -m pytest tests\v10\test_whisp_704_native_guide.py -q`.
Every `.wh` block is built by the **actual Whisper native compiler**, then executed
from an unrelated directory with Python/repository locations removed from PATH on
Windows. Stdout is compared to the documented result. The suite also checks that
an unsupported native call produces a real compiler error.

Do not use native compilation as a sandbox: arbitrary source is still code you
must trust. Installers, cross-platform execution, browser behavior and optional
IDE workflows need their own real acceptance tests.
