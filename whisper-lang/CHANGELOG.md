# Changelog

All notable changes to the Whisper Programming Language (`.wh`) are documented in this file.

## [1.0.0] - 2026-12-13

### Added
- Complete standalone `whisper_core` compiler pipeline (lexer, parser, typechecker, IR, codegen).
- Native executable, WebAssembly (`wasm32`), and Bytecode VM targets.
- Package manager (`whisper.toml`, lockfiles, workspace resolution).
- Standard library modules for IO, networking, JSON, crypto, concurrency, and testing.
- Ten flagship showcase applications in `examples/`.

### Migration Notes (from 0.x to 1.0.0)
- Replace `var` declarations with `let` and `let mut`.
- Explicit `module <name>` header is recommended at the top of `.wh` files.
- Update `whisper.toml` manifest version field to `edition = "2026"`.
