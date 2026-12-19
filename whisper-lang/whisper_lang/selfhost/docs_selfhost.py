"""WHISP2-084-R2: Self-hosting architecture & bootstrap guide generator.

Generates docs/SELF_HOSTING.md documenting the Whisper Lang v2.0
self-hosting architecture, bootstrap stages, and compiler pipeline.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


SELF_HOSTING_MD = """# Whisper Lang v2.0 Self-Hosting Architecture & Bootstrap Guide

## Overview

Whisper Lang v2.0 achieves self-hosting through a multi-stage bootstrap
process. The compiler core (written in `.wh`) is compiled by a Python
Stage-0 compiler into executable bytecode, which then runs on the Whisper
VM to compile itself and other `.wh` programs.

## Architecture Layers

### Stage 0: Python Bootstrap Compiler (`bootstrap_stage1.py`)

- **Language**: Python 3.10+
- **Purpose**: Compile `.wh` source into WHIR bytecode (`.whbc`)
- **Input**: Whisper source files (`.wh`)
- **Output**: WHIR bytecode files (`.whbc`)
- **Key modules**: `bootstrap_stage1.py`, `BootstrapCompiler`

The Stage-0 compiler is a minimal Python implementation that:
1. Lexes Whisper source into tokens
2. Parses a restricted subset of Whisper syntax
3. Emits WHIR bytecode instructions
4. Writes `.whbc` files for Stage-1 consumption

### Stage 1: Self-Hosted Compiler Core (`whc.wh`)

- **Language**: Whisper (`.wh`)
- **Purpose**: Full-featured Whisper compiler written in Whisper
- **Input**: Whisper source files (`.wh`)
- **Output**: WHIR bytecode (`.whbc`) or native executables
- **Key modules**: `whc.wh`, `lexer.wh`, `parser.wh`, `typechecker.wh`, `whir_builder.wh`, `whir_opt.wh`, `native_codegen.wh`, `wasm_emit.wh`

The Stage-1 compiler is the self-hosted compiler core. It is compiled
by Stage-0 into `.whbc`, then runs on the Whisper VM to compile itself
and other programs.

### Stage 2: Optimizing Compiler (`whc2`)

- **Language**: Whisper (`.wh`), compiled by Stage-1
- **Purpose**: Production-grade optimizing compiler
- **Features**: DCE, constant folding, inlining, cross-module optimization
- **Output**: Highly optimized native code or WASM

## Bootstrap Pipeline

```
┌─────────────────────────────────────────────────────────────────┐
│                    STAGE 0 (Python)                             │
│  bootstrap_stage1.py ──► whc.whbc                               │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    STAGE 1 (Whisper VM)                         │
│  whc.whbc (on VM) ──► whc2.whbc                                 │
│  whc.whbc (on VM) ──► stdlib.whbc                               │
│  whc.whbc (on VM) ──► test_runner.whbc                          │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    STAGE 2 (Native)                             │
│  whc2 ──► native executables / WASM                             │
└─────────────────────────────────────────────────────────────────┘
```

## Key Components

### 1. Lexer (`lexer.wh`)

- UTF-8 aware tokenization
- Keywords, literals, operators, identifiers
- Line/column tracking for diagnostics

### 2. Parser (`parser.wh`, `expr_parser.wh`)

- Recursive-descent with Pratt parsing for expressions
- AST node construction
- Error recovery and reporting

### 3. Typechecker (`typechecker.wh`)

- Bidirectional type checking
- Hindley-Milner inference with extensions
- Trait/interface resolution
- Generic monomorphization (`monomorph.wh`)

### 4. WHIR Builder (`whir_builder.wh`)

- SSA-based intermediate representation
- Register allocation
- Basic block construction

### 5. WHIR Optimizer (`whir_opt.wh`)

- Dead code elimination
- Constant folding
- Common subexpression elimination
- Loop invariant code motion

### 6. Backends

- **Native Codegen** (`native_codegen.wh`): LLVM IR → native executable
- **WASM Emitter** (`wasm_emit.wh`): WASM32 binary emission
- **WGSL Shader** (`wasm_webgpu.py`): WebGPU compute shaders

## Bootstrap Commands

```bash
# Stage 0: Compile whc.wh with Python bootstrap
python whisper_lang/selfhost/bootstrap_stage1.py \
    whisper_lang/selfhost/whc.wh \
    build/whc.whbc

# Stage 1: Run whc.whbc on VM to compile itself
whisper run build/whc.whbc -- \
    whisper_lang/selfhost/whc.wh \
    build/whc2.whbc

# Stage 1: Compile standard library
whisper run build/whc.whbc -- \
    whisper_lang/stdlib/ \
    build/stdlib.whbc

# Stage 2: Use whc2 for production builds
./build/whc2 my_program.wh -o my_program
```

## Verification

### Parser Parity Test (`test_sh_parser.py`)

Verifies the self-hosted parser produces structurally identical
ASTs to the Python reference parser for a corpus of test programs.

### Typechecker Parity (`test_sh_typecheck.py`)

Ensures error codes and diagnostics match between Python and
self-hosted typecheckers.

### WASM Parity (`test_sh_wasm.py`)

Confirms WASM output from self-hosted compiler matches reference
implementation behavior.

### Fuzz Testing (`test_sh_fuzz.py`)

Generates 500 random `.wh` programs, compiles with Stage-2 `whc2`,
and verifies they execute without crashes.

## File Layout

```
whisper_lang/
├── selfhost/
│   ├── bootstrap_stage1.py      # Stage 0 compiler
│   ├── whc.wh                   # Self-hosted compiler core
│   ├── lexer.wh                 # UTF-8 lexer
│   ├── parser.wh                # Recursive-descent parser
│   ├── expr_parser.wh           # Pratt expression parser
│   ├── ast.wh                   # AST node definitions
│   ├── typechecker.wh           # Bidirectional typechecker
│   ├── monomorph.wh             # Generic monomorphization
│   ├── whir_builder.wh          # WHIR SSA builder
│   ├── whir_opt.wh              # WHIR optimizer
│   ├── native_codegen.wh        # LLVM backend
│   ├── wasm_emit.wh             # WASM32 emitter
│   ├── test_runner.wh           # std::test runner
│   ├── whc_driver.wh            # CLI driver
│   ├── whdoc.wh                 # Doc extractor
│   ├── test_sh_parser.py        # Parser parity tests
│   ├── test_sh_typecheck.py     # Typechecker parity tests
│   ├── test_sh_wasm.py          # WASM parity tests
│   ├── test_sh_fuzz.py          # Fuzz tests
│   ├── test_sh_opt.py           # WHIR optimizer tests
│   ├── test_sh_edges.py         # Edge case regression tests
│   └── docs_selfhost.py         # This generator
└── docs/
    └── SELF_HOSTING.md          # Generated documentation
```

## Running the Documentation Generator

```bash
python whisper_lang/selfhost/docs_selfhost.py
```

This writes `docs/SELF_HOSTING.md` with the current architecture
documentation.

---

*Generated by `docs_selfhost.py` — part of WHISP2-084-R2*
"""


def generate_docs(output_path: str | Path = None) -> Path:
    """Generate the SELF_HOSTING.md documentation file."""
    if output_path is None:
        output_path = ROOT / "docs" / "SELF_HOSTING.md"
    else:
        output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(SELF_HOSTING_MD, encoding="utf-8")
    return output_path


def main() -> int:
    """CLI entry point: generate docs/SELF_HOSTING.md."""
    if len(sys.argv) > 1:
        output = Path(sys.argv[1])
    else:
        output = ROOT / "docs" / "SELF_HOSTING.md"

    path = generate_docs(output)
    print(f"Generated {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
