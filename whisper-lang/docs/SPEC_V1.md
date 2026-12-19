# Whisper Programming Language (`v1.0.0`) Specification

## 1. Overview
Whisper (`.wh`) is a standalone, statically-typed, IDE-independent programming language designed for systems, AI workflows, WebAssembly, and native executables.

## 2. Lexical Structure
- **Comments**: `//` single-line comments, `/* ... */` block comments.
- **Identifiers**: `[a-zA-Z_][a-zA-Z0-9_]*`.
- **Keywords**: `module`, `import`, `struct`, `enum`, `fn`, `let`, `mut`, `if`, `else`, `for`, `in`, `while`, `return`, `match`, `true`, `false`.

## 3. Type System
- **Primitives**: `int`, `float`, `bool`, `string`, `void`.
- **Compound Types**: `list<T>`, `map<K, V>`, `option<T>`, `result<T, E>`.
- **User-Defined Types**: `struct` product types and `enum` sum types.

## 4. Functions & Control Flow
- Functions are declared with `fn name(arg: Type) -> ReturnType { ... }`.
- Control flow supports `if`/`else`, `for item in collection`, `while cond`, and exhaustive `match` expressions.

## 5. Modules & Packages
- Every `.wh` file begins with an optional `module <name>` declaration.
- Dependencies are declared in `whisper.toml` and resolved via the Whisper package manager.

## 6. Compilation Targets
- **Native**: `whisper build --target native` produces standalone binaries.
- **WebAssembly**: `whisper build --target wasm32` produces `.wasm` modules.
- **Bytecode VM**: `whisper run <file.wh>` executes directly on the Whisper VM.
