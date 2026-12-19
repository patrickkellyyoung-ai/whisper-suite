# Whisper Language Specification (`.wh`) — v0.1.0-alpha

## 1. Overview
Whisper (`.wh`) is a statically typed, memory-safe, standalone systems and application programming language with optional Python interoperability (`pyimport`), deterministic resource cleanup (`drop_scopes`), and both VM and native/LLVM backends.

## 2. Lexical Rules
- **Encoding**: UTF-8 source files with `.wh` extension.
- **Comments**: Line comments `// ...`, block comments `/* ... */`.
- **Identifiers**: `[A-Za-z_][A-Za-z0-9_]*`.
- **Keywords**: `fn`, `let`, `mut`, `struct`, `enum`, `trait`, `impl`, `if`, `else`, `for`, `in`, `while`, `return`, `pub`, `pyimport`, `true`, `false`, `null`.
- **Literals**: Integer (`42`, `0xff`), float (`3.14`), string (`"..."`), boolean (`true`, `false`).

## 3. Indentation & Blocks
- Blocks are delimited by `{ ... }` with optional newline-based statement separation.

## 4. Expressions & Types
- Primitives: `i64`, `f64`, `bool`, `str`, `void`.
- Compounds: `List<T>`, `Map<K, V>`, `Result<T, E>`, `Option<T>`, user `struct` and `enum`.
- Operators: arithmetic (`+`, `-`, `*`, `/`, `%`), comparison (`==`, `!=`, `<`, `<=`, `>`, `>=`), logical (`&&`, `||`, `!`).

## 5. Ownership & Deterministic Cleanup
- Values have lexical scope ownership; `drop_scopes` inserts deterministic LIFO cleanup at scope exit, early return, and error unwind.
- Null-safety is enforced statically via `Option<T>` and non-nullable references.

## 6. Python Interop (`pyimport`)
- `pyimport module_name` binds an external Python module through the standalone Whisper runtime bridge.

## 7. Execution Model
- Standalone CLI: `whisper run`, `whisper build`, `whisper check`, `whisper test`, `whisper fmt`.
- Backends: Bytecode VM (`whisper_lang/vm`) and Native/LLVM IR (`whisper_lang/codegen`).
