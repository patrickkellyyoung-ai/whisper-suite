# Master Project Blueprint: Whisper Programming Language (`whisper` / `.wh`) + Optional Whisper IDE

**Status:** Parked in Roadmap (Queued after Whisper APEX)  
**Language Name:** Whisper (replaces draft AI names *Aura* / *Nova*)  
**Extension:** `.wh`  
**Standalone CLI:** `whisper run` · `whisper build` · `whisper check` · `whisper repl` · `whisper pkg` · `whisper fmt` · `whisper lint` · `whisper test` · `whisper lsp`  
**Philosophy:** *"Make simple things effortless, complex things possible, and dangerous things explicit."*

---

## Core Architectural Laws (Non-Negotiable)
1. **100% IDE Independence:** `whisper` compiler, runner, package manager, formatter, linter, test runner, debugger, and LSP must work standalone in Notepad, VS Code, terminal, or APEX. The optional **Whisper IDE** must NEVER contain a private compiler implementation.
2. **Interpreter ↔ Native Equivalence:** `whisper run` (fast Rust bytecode VM / interpreter) and `whisper build` (standalone native `.exe` via Cranelift / C11 / LLVM backend) must produce identical outputs and exit codes for every supported program.
3. **Python Ease + Rust Safety + Modern Power:** Statically typed with local type inference, immutable by default (`let` / `var`), `Option<T>` + `Result<T, E>` with `?`, algebraic enums + exhaustive `match`, traits, generics, honest scoped ownership/borrowing (`move`, `&T`, `&mut T`, deterministic resource cleanup), and structured `async`/`await` + channels.
4. **Day-1 Seamless Python Interop (`pyimport`):** Call `pyimport torch`, `pyimport numpy as np`, `pyimport atlas` directly so Whisper has a massive ecosystem immediately.
5. **Optional AI Assistance (APEX):** The optional Whisper IDE can connect to **Whisper APEX** (powered by **Whisper ATLAS**) for code explanation, diff-reviewed edits, test generation, and diagnostic debugging — while remaining 100% functional when APEX/ATLAS are offline.

---

## 2-Wave Swarm Execution Plan (175 Tickets Total, ~58,000 pts)

### Wave 1 — Standalone Whisper Compiler, Runtime, Stdlib & Toolchain (`WHISP-001` .. `WHISP-115`, 115 Tickets)
- **Group A — Spec & Frontend (25 tickets):** Formal spec, conformance fixtures, UTF-8 source manager, indentation lexer with error recovery, Pratt expression parser, statement parser, structs/enums/traits/generics/async parser.
- **Group B — Type System, Ownership & Semantics (25 tickets):** Hierarchical symbol/module resolver with visibility, primitive + compound types, Hindley-Milner-lite local inference, generics, traits, `Option`/`Result`, tagged unions, exhaustiveness checking, scoped ownership/borrowing + deterministic cleanup, constant eval & semantic regression suite.
- **Group C — IR, Interpreter/VM, Native Compiler & Targets (25 tickets):** Typed SSA IR + verifier, fast interpreter/VM + standalone REPL, native compilation (`whisper build` → real standalone `.exe` via Cranelift/C11/LLVM), constant folding/DCE/inlining, debug/release profiles, WebAssembly alpha subset, interpreter-vs-native equivalence suite.
- **Group D — Runtime, Stdlib & `pyimport` (25 tickets):** Runtime init, allocator, UTF-8 strings, owned resource cleanup, dynamic arrays/hash maps/sets/iterators, filesystem + JSON + struct serialization, `async`/`await` + spawned tasks + bounded channels, core/math/string/time stdlib, and **Day-1 `pyimport` CPython interop bridge**.
- **Group E — Standalone CLI, Package Manager, Formatter, Linter, Debugger & LSP (15 tickets):** `whisper run/build/check/repl`, `whisper pkg` (manifest, resolver, lockfile, checksum integrity), `whisper fmt` (idempotent), `whisper lint`, `whisper test` + assertions, CLI debugger, and standards-compliant `whisper lsp` (diagnostics, completion, go-to-definition, hover, format).
- **Wave 1 Hard Gate (No IDE Allowed):** Build, test, format, and run a multi-module JSON inventory app compiled to a standalone `.exe` purely from the terminal.

### Wave 2 — Optional Whisper IDE, APEX Integration & Adversarial Release QA (`WHISP-116` .. `WHISP-175`, 60 Tickets)
- **Group F — Optional Whisper IDE (25 tickets):** Separate installable desktop/web shell (no embedded compiler!), workspace manager, resizable panels, themes, multi-tab code editor with syntax highlighting, LSP-backed autocomplete/inline diagnostics/navigation, file explorer, project wizard, Build/Run/Test output panels, visual breakpoint debugger + variable inspector + call stack, and **optional Whisper APEX AI assistant** (explain, diff-gated edits, test gen, error diagnosis).
- **Group G — Integration, Conformance, Performance, Adversarial QA & Release (35 tickets):** Full frontend/interpreter/native/stdlib/toolchain integration, lexer/parser/type/ownership conformance, execution equivalence, compiler/runtime/memory benchmarks vs Python & Rust, AST stub detection, hardcoded-output detection, test-tampering audit, compiler fuzzing, **IDE-Independence Audit** (uninstall IDE and verify full CLI), separate Compiler & IDE installers, demo apps, and **Whisper 0.1 Alpha Release Sign-Off**.
