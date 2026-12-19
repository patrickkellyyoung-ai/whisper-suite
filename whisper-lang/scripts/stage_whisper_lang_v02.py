"""Stage Whisper Lang v0.2 Daily-Driver Expansion (60 tickets, WHISP-201..260) into LOCKED Agora."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects")
from swarm_agora import agora_ledger as L

REPO_ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_lang")
PLAN_V02 = REPO_ROOT / "plans" / "whisper_lang_v02_tickets.json"

# (num, track_group, tier, pts, title, file, deliverable, acceptance)
V02_SPECS: list[tuple[int, str, str, int, str, str, str, str]] = [
    # TRACK 1: UNIFIED FULL-LANGUAGE FRONTEND & ERGONOMICS (WHISP-201..210)
    (201, "Track 1 — Unified Frontend & Ergonomics", "M", 340,
     "Canonical unified parser supporting indent and brace blocks",
     "whisper_lang/frontend/unified_parser.py",
     "Single AST parser handling both Python-indent and optional brace blocks with exact (line, col) spans for all constructs.",
     "pytest tests/v02/test_whisp_201_unified_parser.py parses indent, brace, struct, enum, match, async & pyimport cleanly."),
    (202, "Track 1 — Unified Frontend & Ergonomics", "M", 340,
     "Full-language `whisper check` static validator",
     "whisper_lang/sema/full_checker.py",
     "Wire `whisper check` to validate full functions, structs, imports, types, and undefined variables without skipping blocks.",
     "pytest tests/v02/test_whisp_202_full_check.py catches real undefined names, bad arity & syntax errors inside functions."),
    (203, "Track 1 — Unified Frontend & Ergonomics", "M", 340,
     "Real `let` immutability & `var` mutability enforcement",
     "whisper_lang/sema/mutability_v2.py",
     "Reject reassignment to `let` bindings at check/run time while permitting `var` mutation with actionable fix hints.",
     "pytest tests/v02/test_whisp_203_mutability.py rejects `let` reassignment and allows `var` updates."),
    (204, "Track 1 — Unified Frontend & Ergonomics", "M", 350,
     "Full `match` pattern matching runtime & compiler",
     "whisper_lang/vm/pattern_match.py",
     "Compile and execute `match` over literals, ranges, Ok/Err, Some/None, struct destructuring, wildcards, and `if` guards.",
     "pytest tests/v02/test_whisp_204_match.py executes nested match arms including Result & Option destructuring."),
    (205, "Track 1 — Unified Frontend & Ergonomics", "M", 340,
     "Error propagation operator `?` for Result and Option",
     "whisper_lang/vm/try_operator.py",
     "Support Rust-style postfix `expr?` inside Result/Option-returning functions to early-return Err/None cleanly.",
     "pytest tests/v02/test_whisp_205_try_op.py verifies happy-path unwrapping and early Err propagation."),
    (206, "Track 1 — Unified Frontend & Ergonomics", "M", 335,
     "Arrow lambdas, closures & higher-order pipe chains",
     "whisper_lang/vm/closures.py",
     "Support `(x) => x * 2`, multi-arg lambdas, lexical closure capture, and multi-stage `|>` pipe chains with partial args.",
     "pytest tests/v02/test_whisp_206_closures.py verifies closure capture and chained `|>` pipelines."),
    (207, "Track 1 — Unified Frontend & Ergonomics", "M", 335,
     "List & map comprehensions, slicing & spread syntax",
     "whisper_lang/vm/comprehensions.py",
     "Support `[x * 2 for x in nums if x > 0]`, `{k: v for ...}`, negative indexing, slices `xs[1:4]`, and list/struct spread.",
     "pytest tests/v02/test_whisp_207_comprehensions.py validates comprehensions, slices & spread."),
    (208, "Track 1 — Unified Frontend & Ergonomics", "M", 340,
     "Enum algebraic data types & methods (`impl` blocks)",
     "whisper_lang/vm/enums_impl.py",
     "Support `enum` with payload variants and `impl TypeName:` method blocks callable as `obj.method(...)`.",
     "pytest tests/v02/test_whisp_208_enums_impl.py runs enum payloads and struct/enum methods."),
    (209, "Track 1 — Unified Frontend & Ergonomics", "M", 340,
     "Rust-style rich diagnostics with source snippets & suggestions",
     "whisper_lang/diagnostics/pretty.py",
     "Render colored/plain source-line carets, error codes (`W001`..), and fuzzy 'did you mean?' identifier suggestions.",
     "pytest tests/v02/test_whisp_209_diagnostics.py verifies caret alignment and typo suggestions."),
    (210, "Track 1 — Unified Frontend & Ergonomics", "M", 335,
     "String interpolation v2 (expressions, format specs & multiline)",
     "whisper_lang/vm/fstrings.py",
     "Support full expression interpolation `\"{user.name}: {total:.2f}\"`, escaped braces `{{}}`, and triple-quoted strings.",
     "pytest tests/v02/test_whisp_210_fstrings.py tests expressions, format specifiers, and multiline strings."),

    # TRACK 2: NATIVE .EXE COMPILER v2 (WHISP-211..220)
    (211, "Track 2 — Native .exe Compiler v2", "L", 370,
     "Native `.exe` codegen for `match`, `enum`, `Result` & `?`",
     "whisper_lang/codegen/native_patterns.py",
     "Emit compilable Rust `enum`, `match`, `Result<T, E>`, `Ok`/`Err`, and `?` propagation into native `.exe` binaries.",
     "pytest tests/v02/test_whisp_211_native_match.py compiles and runs a native `.exe` using enums, Result & match."),
    (212, "Track 2 — Native .exe Compiler v2", "L", 360,
     "Native `.exe` codegen for `List<T>`, `Map<K, V>` & iteration",
     "whisper_lang/codegen/native_collections.py",
     "Emit `Vec<T>` and `HashMap<K, V>` literals, `.push()`, indexing, `.len()`, and `for` iteration in native `.exe`.",
     "pytest tests/v02/test_whisp_212_native_collections.py compiles and executes list/map native `.exe`."),
    (213, "Track 2 — Native .exe Compiler v2", "M", 350,
     "Native `.exe` file I/O (`fs.read_text`, `fs.write_text`, `fs.exists`)",
     "whisper_lang/codegen/native_fs.py",
     "Emit zero-dependency `std::fs` runtime helpers so compiled `.exe` binaries read/write files natively.",
     "pytest tests/v02/test_whisp_213_native_fs.py compiles an `.exe` that reads, transforms, and writes a real file."),
    (214, "Track 2 — Native .exe Compiler v2", "M", 350,
     "Native `.exe` CLI `argv`, `env` & exit codes",
     "whisper_lang/codegen/native_cli_rt.py",
     "Expose `argv`, `env`, and `exit(code)` in compiled native `.exe` binaries via `std::env` and `std::process::exit`.",
     "pytest tests/v02/test_whisp_214_native_argv.py passes CLI args and env vars to a compiled `.exe` and verifies exit codes."),
    (215, "Track 2 — Native .exe Compiler v2", "L", 370,
     "Native `.exe` zero-dep JSON parser & serializer runtime",
     "whisper_lang/codegen/native_json.py",
     "Embed a lightweight zero-dependency Rust JSON parser/serializer in native builds for `json.loads` and `json.dumps`.",
     "pytest tests/v02/test_whisp_215_native_json.py parses and serializes nested JSON inside a standalone `.exe`."),
    (216, "Track 2 — Native .exe Compiler v2", "M", 350,
     "Native `.exe` string methods & format interpolation",
     "whisper_lang/codegen/native_strings.py",
     "Support `.split()`, `.trim()`, `.replace()`, `.contains()`, `.to_upper()`, `.to_lower()`, and `format!` interpolation natively.",
     "pytest tests/v02/test_whisp_216_native_strings.py compiles and runs string-processing native `.exe`."),
    (217, "Track 2 — Native .exe Compiler v2", "M", 350,
     "Native `.exe` `impl` methods & multi-module visibility",
     "whisper_lang/codegen/native_modules.py",
     "Compile multi-file `.wh` packages with `pub` functions, structs, and `impl` blocks cleanly into a single `.exe`.",
     "pytest tests/v02/test_whisp_217_native_modules.py compiles a 3-file Whisper project to a standalone `.exe`."),
    (218, "Track 2 — Native .exe Compiler v2", "M", 345,
     "Source-mapped Whisper error reporter for native `rustc` failures",
     "whisper_lang/codegen/native_diag.py",
     "Map generated Rust line numbers back to original `.wh` file/line spans so users see Whisper errors, not raw Rust.",
     "pytest tests/v02/test_whisp_218_native_diag.py verifies intentional native build errors cite the exact `.wh` line."),
    (219, "Track 2 — Native .exe Compiler v2", "M", 340,
     "Incremental native build cache (`whisper build --native`)",
     "whisper_lang/codegen/native_cache.py",
     "Hash `.wh` dependency graph + compiler version to skip redundant `rustc` invocations when source is unchanged.",
     "pytest tests/v02/test_whisp_219_native_cache.py proves second identical build hits cache in <50ms."),
    (220, "Track 2 — Native .exe Compiler v2", "M", 350,
     "VM vs Native `.exe` differential equivalence suite (25 programs)",
     "tests/v02/test_whisp_220_vm_native_equiv.py",
     "Execute 25 diverse `.wh` programs on both `whisper run` and `whisper build -o .exe` and assert byte-identical stdout.",
     "pytest tests/v02/test_whisp_220_vm_native_equiv.py passes all 25 VM-vs-Native equivalence checks."),

    # TRACK 3: SEAMLESS PYIMPORT & NATIVE AI ECOSYSTEM (WHISP-221..230)
    (221, "Track 3 — PyImport & Native AI", "M", 340,
     "Enhanced `pyimport` (`from py:pkg import a, b` & lazy loading)",
     "whisper_lang/runtime/pyimport_v2.py",
     "Support `pyimport pkg.sub as alias`, `from py:pkg import fn1, fn2`, and clean missing-package install hints.",
     "pytest tests/v02/test_whisp_221_pyimport_v2.py verifies submodule imports, from-imports & actionable error hints."),
    (222, "Track 3 — PyImport & Native AI", "M", 340,
     "Safe Python exception -> Whisper `Result` bridge (`py_try`)",
     "whisper_lang/runtime/py_bridge_safe.py",
     "Provide `py_try(fn, *args)` returning `Ok(val)` or `Err(msg)` so Python exceptions integrate cleanly with Whisper `Result`.",
     "pytest tests/v02/test_whisp_222_py_try.py verifies Python exceptions convert cleanly to `Err` values."),
    (223, "Track 3 — PyImport & Native AI", "M", 340,
     "Whisper virtualenv & Python package helper (`whisper pkg py-add`)",
     "whisper_lang/pkg/py_deps.py",
     "Declare optional `[python-dependencies]` in `whisper.toml` and verify/list installed Python packages cleanly.",
     "pytest tests/v02/test_whisp_223_py_deps.py validates `[python-dependencies]` parsing and environment audit."),
    (224, "Track 3 — PyImport & Native AI", "M", 350,
     "First-class `std.atlas` streaming & chat client",
     "whisper_lang/stdlib/atlas_v2.py",
     "Provide `atlas.models()`, `atlas.chat(model, prompt)`, `atlas.stream(model, prompt)` returning typed Whisper `Result`.",
     "pytest tests/v02/test_whisp_224_atlas_v2.py tests against local mock HTTP + optional live ATLAS detection."),
    (225, "Track 3 — PyImport & Native AI", "M", 340,
     "First-class `std.apex` agent tool bridge",
     "whisper_lang/stdlib/apex_bridge.py",
     "Allow Whisper `.wh` scripts to query Whisper APEX status, personas, and run authorized tasks gracefully when APEX is live.",
     "pytest tests/v02/test_whisp_225_apex_bridge.py verifies live/offline graceful Result handling."),
    (226, "Track 3 — PyImport & Native AI", "M", 340,
     "Structured AI JSON extraction helper (`atlas.extract_json`)",
     "whisper_lang/stdlib/atlas_structured.py",
     "Helper to prompt a model and validate/parse JSON into a Whisper `type`/`struct` returning `Result<T, str>`.",
     "pytest tests/v02/test_whisp_226_atlas_json.py validates schema extraction and malformed-JSON error handling."),
    (227, "Track 3 — PyImport & Native AI", "M", 340,
     "Async `pyimport` coroutine & threadpool bridge",
     "whisper_lang/runtime/py_async_bridge.py",
     "Await Python coroutines and offload blocking Python calls via `await py_async(...)` without blocking Whisper's event loop.",
     "pytest tests/v02/test_whisp_227_py_async.py runs concurrent async Whisper + Python tasks."),
    (228, "Track 3 — PyImport & Native AI", "M", 340,
     "Zero-copy NumPy/Tensor buffer interop in `std.tensor`",
     "whisper_lang/stdlib/tensor_v2.py",
     "Support vector dot, cosine similarity, matmul, mean/std, and seamless conversion to/from Python lists and NumPy if installed.",
     "pytest tests/v02/test_whisp_228_tensor_v2.py verifies numerical accuracy on matrix & cosine ops."),
    (229, "Track 3 — PyImport & Native AI", "M", 335,
     "Prompt template & local RAG chunker stdlib (`std.text_ai`)",
     "whisper_lang/stdlib/text_ai.py",
     "Chunk text with overlap, tokenize estimates, and render typed prompt templates cleanly in pure Whisper stdlib.",
     "pytest tests/v02/test_whisp_229_text_ai.py verifies deterministic chunking and template rendering."),
    (230, "Track 3 — PyImport & Native AI", "M", 340,
     "PyImport compatibility & sandbox stress test suite",
     "tests/v02/test_whisp_230_pyimport_suite.py",
     "Verify 15 standard Python modules (`json`, `math`, `sqlite3`, `pathlib`, `re`, `csv`, `hashlib`, etc.) work cleanly from `.wh`.",
     "pytest tests/v02/test_whisp_230_pyimport_suite.py passes all 15 real `.wh` + `pyimport` scripts."),

    # TRACK 4: EVERYDAY BATTERIES-INCLUDED STDLIB (WHISP-231..240)
    (231, "Track 4 — Everyday Stdlib", "M", 340,
     "Built-in `std.sqlite` database module (Result-based)",
     "whisper_lang/stdlib/sqlite_lib.py",
     "Open SQLite databases, run parameterized queries/transactions, and return typed dict rows wrapped in `Result`.",
     "pytest tests/v02/test_whisp_231_sqlite.py creates tables, inserts, queries & handles SQL errors via `Err`."),
    (232, "Track 4 — Everyday Stdlib", "M", 345,
     "Built-in `std.http` micro-server + client (`http.serve`, `http.get/post`)",
     "whisper_lang/stdlib/http_server.py",
     "Add a clean local HTTP route server (`app.get('/path', handler)`) alongside `http.get/post` returning `Result`.",
     "pytest tests/v02/test_whisp_232_http_server.py boots a real local HTTP server from Whisper and hits it live."),
    (233, "Track 4 — Everyday Stdlib", "M", 335,
     "Built-in `std.regex` regular expressions module",
     "whisper_lang/stdlib/regex_lib.py",
     "Provide `regex.match`, `regex.find_all`, `regex.replace`, and `regex.compile` with `Result`-wrapped pattern errors.",
     "pytest tests/v02/test_whisp_233_regex.py validates matches, captures & invalid-pattern `Err` handling."),
    (234, "Track 4 — Everyday Stdlib", "M", 335,
     "Built-in `std.datetime` dates, parsing, formatting & durations",
     "whisper_lang/stdlib/datetime_lib.py",
     "Provide `now()`, `parse_iso()`, `format()`, `add_days()`, and `diff_seconds()` with timezone-aware UTC/local support.",
     "pytest tests/v02/test_whisp_234_datetime.py verifies ISO round-trips and duration arithmetic."),
    (235, "Track 4 — Everyday Stdlib", "M", 335,
     "Built-in `std.path` & `std.fs` v2 (glob, walk, atomic write, copy)",
     "whisper_lang/stdlib/fs_v2.py",
     "Add `fs.glob`, `fs.walk`, `fs.write_atomic`, `fs.copy`, `fs.mkdir_p`, and `path.join/stem/ext` returning `Result`.",
     "pytest tests/v02/test_whisp_235_fs_v2.py tests atomic writes, globbing & safe error paths."),
    (236, "Track 4 — Everyday Stdlib", "M", 335,
     "Built-in `std.cli` declarative CLI flag & subcommand parser",
     "whisper_lang/stdlib/cli_lib.py",
     "Let `.wh` scripts declare flags, defaults, and help text in 5 lines with automatic `--help` generation.",
     "pytest tests/v02/test_whisp_236_cli_lib.py parses flags, positional args & rejects missing required args."),
    (237, "Track 4 — Everyday Stdlib", "M", 335,
     "Built-in `std.process` safe command runner with timeouts",
     "whisper_lang/stdlib/process_lib.py",
     "Run external commands capturing stdout, stderr, exit code, and timeout errors as `Result<ProcessOutput, str>`.",
     "pytest tests/v02/test_whisp_237_process.py verifies real subprocess output, exit codes & timeout handling."),
    (238, "Track 4 — Everyday Stdlib", "M", 335,
     "Built-in `std.log` structured colored console & JSON file logger",
     "whisper_lang/stdlib/log_lib.py",
     "Provide `log.info/warn/error/debug` with structured key-value fields and optional JSONL file sink.",
     "pytest tests/v02/test_whisp_238_log.py verifies log levels and JSONL file output."),
    (239, "Track 4 — Everyday Stdlib", "M", 335,
     "Built-in `std.archive` zip/tar create, list & safe extract",
     "whisper_lang/stdlib/archive_lib.py",
     "Create and safely extract `.zip` archives with built-in ZipSlip path-traversal protection.",
     "pytest tests/v02/test_whisp_239_archive.py round-trips archives and blocks `../` traversal."),
    (240, "Track 4 — Everyday Stdlib", "M", 335,
     "Unified stdlib registry v2 wiring all 20 modules into `whisper run`",
     "whisper_lang/stdlib/registry_v2.py",
     "Register every v0.1 + v0.2 stdlib module so `import std.<name>` and `import <name>` work seamlessly in `full_runtime.py`.",
     "pytest tests/v02/test_whisp_240_registry_v2.py imports and smoke-tests all 20 stdlib modules from `.wh`."),

    # TRACK 5: PRO DX — REPL, FORMATTER, LSP & WHISPER IDE v2 (WHISP-241..250)
    (241, "Track 5 — Pro DX & Whisper IDE v2", "M", 345,
     "Multi-line full-language `whisper repl` with persistent state",
     "whisper_lang/vm/repl_v2.py",
     "Upgrade `whisper repl` to support multi-line `fun`/`type`/`if`/`for` blocks, `pyimport`, `:help`, `:vars`, `:reset`.",
     "pytest tests/v02/test_whisp_241_repl_v2.py runs multi-line function definitions and calls in a REPL session."),
    (242, "Track 5 — Pro DX & Whisper IDE v2", "M", 340,
     "Comment-preserving idempotent `whisper fmt` v2",
     "whisper_lang/tools/formatter_v2.py",
     "Format both indent-style and brace-style `.wh` files cleanly while preserving inline/block comments and blank lines.",
     "pytest tests/v02/test_whisp_242_fmt_v2.py verifies idempotence (`fmt(fmt(x)) == fmt(x)`) across all examples."),
    (243, "Track 5 — Pro DX & Whisper IDE v2", "M", 340,
     "Smart `whisper lint` v2 (unused vars, unreachable code, style)",
     "whisper_lang/tools/linter_v2.py",
     "Detect unused variables, shadowed bindings, unreachable statements after `return`, and style issues with line numbers.",
     "pytest tests/v02/test_whisp_243_lint_v2.py flags real unused/unreachable defects and stays quiet on clean code."),
    (244, "Track 5 — Pro DX & Whisper IDE v2", "M", 340,
     "Upgraded `whisper test` runner for full `.wh` test functions",
     "whisper_lang/tools/test_runner_v2.py",
     "Discover and run `fun test_*():` functions inside `.wh` files with pass/fail summary, timing, and failure tracebacks.",
     "pytest tests/v02/test_whisp_244_test_runner_v2.py runs real `test_*.wh` files with passing and failing assertions."),
    (245, "Track 5 — Pro DX & Whisper IDE v2", "M", 340,
     "Auto-doc generator (`whisper doc <file/dir>`)",
     "whisper_lang/tools/docgen.py",
     "Extract `///` doc comments, function signatures, and `type` fields into clean Markdown API docs.",
     "pytest tests/v02/test_whisp_245_docgen.py generates Markdown docs from commented `.wh` files."),
    (246, "Track 5 — Pro DX & Whisper IDE v2", "M", 345,
     "LSP v2 live diagnostics, hover signatures & stdlib completion",
     "whisper_lang/lsp/lsp_v2.py",
     "Wire `full_checker.py` + `registry_v2.py` into `whisper lsp` for real diagnostics, function hover docs & stdlib completions.",
     "pytest tests/v02/test_whisp_246_lsp_v2.py verifies live JSON-RPC diagnostics, hover & completion over stdio."),
    (247, "Track 5 — Pro DX & Whisper IDE v2", "M", 345,
     "Whisper IDE v2 Run / Build-Native `.exe` / Doctor / Format API",
     "ide/server_v2.py",
     "Upgrade `ide/server.py` endpoints so the IDE can run `.wh`, compile native `.exe`, run `whisper test`, and show `doctor`.",
     "pytest tests/v02/test_whisp_247_ide_server_v2.py exercises live HTTP endpoints for run, native build & doctor."),
    (248, "Track 5 — Pro DX & Whisper IDE v2", "M", 340,
     "Whisper IDE standalone desktop window launcher (`whisper ide --window`)",
     "whisper_lang/cli/ide_window.py",
     "Launch `ide/server.py` and open it in its own frameless Edge/Chrome `--app=` desktop window cleanly.",
     "pytest tests/v02/test_whisp_248_ide_window.py verifies server startup, URL wiring & clean dry-run launch command."),
    (249, "Track 5 — Pro DX & Whisper IDE v2", "M", 335,
     "Interactive `whisper new` templates (cli, web-api, ai-app, native-exe)",
     "whisper_lang/cli/templates_v2.py",
     "Add `--template cli|web-api|ai-app|native-exe` to `whisper new` generating immediately runnable projects.",
     "pytest tests/v02/test_whisp_249_templates_v2.py scaffolds all 4 templates and runs each one cleanly."),
    (250, "Track 5 — Pro DX & Whisper IDE v2", "M", 340,
     "VS Code TextMate grammar & `.wh` extension package",
     "editors/vscode/syntaxes/whisper.tmLanguage.json",
     "Ship a real VS Code syntax + language-configuration bundle so `.wh` files have full highlighting in VS Code too.",
     "pytest tests/v02/test_whisp_250_vscode_ext.py validates JSON schema, regexes & manifest completeness."),

    # TRACK 6: REAL DAILY-DRIVER APPS, RUST CORE & v0.2 RELEASE GATE (WHISP-251..260)
    (251, "Track 6 — Real Apps, Speed & v0.2 Release", "M", 340,
     "Daily-Driver App 1: SQLite Personal Notes & Tasks CLI in `.wh`",
     "examples/notes_cli.wh",
     "Real `.wh` CLI using `std.sqlite` + `std.cli` to add, list, search, and complete notes in a local SQLite DB.",
     "pytest tests/v02/test_whisp_251_notes_app.py runs `whisper run examples/notes_cli.wh` end-to-end."),
    (252, "Track 6 — Real Apps, Speed & v0.2 Release", "M", 340,
     "Daily-Driver App 2: Local JSON REST API Server in `.wh`",
     "examples/todo_api.wh",
     "Real `.wh` HTTP server using `std.http` + `std.json` serving live GET/POST JSON endpoints.",
     "pytest tests/v02/test_whisp_252_todo_api.py starts `examples/todo_api.wh` and verifies live HTTP CRUD."),
    (253, "Track 6 — Real Apps, Speed & v0.2 Release", "M", 345,
     "Daily-Driver App 3: Native `.exe` Folder Analyzer & File Organizer",
     "examples/file_organizer.wh",
     "Pure Whisper `.wh` utility that compiles via `whisper build --native` into a standalone `.exe` and reports file stats.",
     "pytest tests/v02/test_whisp_253_file_org_exe.py compiles to `.exe` and runs it outside the repo."),
    (254, "Track 6 — Real Apps, Speed & v0.2 Release", "M", 340,
     "Daily-Driver App 4: Live Whisper ATLAS AI Assistant CLI in `.wh`",
     "examples/atlas_chat.wh",
     "Clean 30-line `.wh` CLI using `std.atlas` to list zero-copy models and stream answers from Whisper ATLAS.",
     "pytest tests/v02/test_whisp_254_atlas_chat.py verifies CLI flow against a mock ATLAS server."),
    (255, "Track 6 — Real Apps, Speed & v0.2 Release", "M", 340,
     "Daily-Driver App 5: CSV/JSON Data Analyzer with `pyimport`",
     "examples/data_analyzer.wh",
     "Real `.wh` script loading CSV/JSON datasets, computing summary stats, and writing a Markdown report.",
     "pytest tests/v02/test_whisp_255_data_analyzer.py executes `examples/data_analyzer.wh` on sample CSV data."),
    (256, "Track 6 — Real Apps, Speed & v0.2 Release", "L", 360,
     "Rust `whisper_core` bytecode compiler & VM expansion (loops + calls)",
     "whisper_core/src/compiler.rs",
     "Expand `whisper_core` Rust crate with real bytecode compilation for functions, loops, locals, and integer arithmetic.",
     "cargo test in whisper_core passes all new Rust compiler & VM execution tests."),
    (257, "Track 6 — Real Apps, Speed & v0.2 Release", "M", 340,
     "Automated 3-way speed benchmark: Whisper Native `.exe` vs Whisper VM vs Python",
     "benchmarks/whisper_vs_python_bench.py",
     "Reproducible benchmark measuring real compute workloads across Whisper Native `.exe`, Whisper VM, and CPython.",
     "pytest tests/v02/test_whisp_257_speed_bench.py runs the benchmark and records real JSON metrics."),
    (258, "Track 6 — Real Apps, Speed & v0.2 Release", "M", 340,
     "Whisper Lang `v0.2` Cookbook & Beginner-to-Pro Guide",
     "docs/COOKBOOK.md",
     "Friendly Python-to-Whisper guide with copy-pasteable examples for scripts, `pyimport`, SQLite, HTTP, ATLAS AI & native `.exe`.",
     "pytest tests/v02/test_whisp_258_cookbook.py extracts and executes every code block in `docs/COOKBOOK.md`."),
    (259, "Track 6 — Real Apps, Speed & v0.2 Release", "M", 345,
     "Whisper `v0.2` Distribution Packager (Standalone CLI + Optional IDE zips)",
     "scripts/package_whisper_v02.py",
     "Build clean, checksummed `whisper-lang-v0.2.0.zip` and `whisper-ide-v0.2.0.zip` release bundles ready for GitHub.",
     "pytest tests/v02/test_whisp_259_packager.py builds both zips, verifies SHA-256 checksums & clean-room run."),
    (260, "Track 6 — Real Apps, Speed & v0.2 Release", "L", 380,
     "Whisper Lang `v0.2` Daily-Driver Hard Release Gate",
     "tests/v02/test_whisp_260_v02_gate.py",
     "End-to-end release gate verifying unified parser, full check, match/?, 20 stdlib modules, pyimport, native .exe, IDE & 5 real apps.",
     "pytest tests/v02/test_whisp_260_v02_gate.py passes 100% with zero stubs and sealed TEST RECEIPT."),
]


def main() -> None:
    tickets = []
    for num, epic, tier, pts, title, rel_file, deliverable, acceptance in V02_SPECS:
        tickets.append({
            "id": f"WHISP-{num:03d}",
            "epic": epic,
            "tier": tier,
            "points": pts,
            "title": title,
            "file": rel_file,
            "deliverable": deliverable,
            "acceptance": acceptance,
        })

    PLAN_V02.parent.mkdir(parents=True, exist_ok=True)
    PLAN_V02.write_text(json.dumps({
        "project": "Whisper Lang v0.2 — Daily-Driver & Production Expansion",
        "ticket_count": len(tickets),
        "total_points": sum(t["points"] for t in tickets),
        "id_range": "WHISP-201..WHISP-260",
        "tickets": tickets,
    }, indent=2), encoding="utf-8")

    # Keep Agora LOCKED until Kelly says go tomorrow!
    L.set_market_lock(True, "MARKET LOCKED BY KELLY: Whisper Lang v0.2 (60 tickets, WHISP-201..260) stocked for tomorrow's launch.")
    L.set_claims_lock(True, "CLAIMS LOCKED BY KELLY: Whisper Lang v0.2 (60 tickets, WHISP-201..260) stocked for tomorrow's launch.")

    conn = L.get_db()
    try:
        inserted = 0
        updated = 0
        for t in tickets:
            tid = t["id"]
            full_path = f"{REPO_ROOT}\\{t['file'].replace('/', '\\')}"
            title = f"{t['title']} [{t['file']}]"
            desc = (
                f"Project: Whisper Programming Language (.wh) — v0.2 Daily-Driver & Production Expansion\n"
                f"Track: {t['epic']}\n"
                f"Tier: {t['tier']} ({t['points']} pts)\n"
                f"Target File: {full_path}\n"
                f"Deliverable: {t['deliverable']}\n"
                f"Acceptance Test: {t['acceptance']}\n"
                f"Rules: 100% IDE-independent standalone language. Build on existing v0.1 modules cleanly with zero regressions. "
                f"Real working code only — zero stubs, zero fake outputs, zero dummy assertions. "
                f"Must pass real executable pytest/cargo tests and carry a valid sealed Ed25519 TEST RECEIPT via runner_cli.py."
            )
            exists = conn.execute("SELECT id FROM bounties WHERE id = ?", (tid,)).fetchone()
            if exists:
                conn.execute(
                    """UPDATE bounties SET track=?, title=?, description=?, points=?, status='OPEN',
                       assigned_lead=NULL, eligible_members=NULL, claimed_by=NULL, claimed_at=NULL, lease_expires_at=NULL
                       WHERE id=?""",
                    ("Whisper Lang v0.2 Daily-Driver", title, desc, int(t["points"]), tid),
                )
                updated += 1
            else:
                conn.execute(
                    """INSERT INTO bounties
                       (id, track, title, description, points, status, assigned_lead, eligible_members, max_claims, claimed_by, created_at)
                       VALUES (?, ?, ?, ?, ?, 'OPEN', NULL, NULL, 1, NULL, datetime('now','localtime'))""",
                    (tid, "Whisper Lang v0.2 Daily-Driver", title, desc, int(t["points"])),
                )
                inserted += 1
        conn.commit()
        cnt, pts = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(points), 0) FROM bounties WHERE track='Whisper Lang v0.2 Daily-Driver' AND status='OPEN'"
        ).fetchone()
    finally:
        conn.close()

    print(json.dumps({
        "ok": True,
        "market_locked": L.is_market_locked(),
        "claims_locked": L.is_claims_locked(),
        "v02_inserted": inserted,
        "v02_updated": updated,
        "v02_staged_open": cnt,
        "v02_points": pts,
        "plan_file": str(PLAN_V02),
    }, indent=2))


if __name__ == "__main__":
    main()
