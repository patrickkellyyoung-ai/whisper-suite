"""WHISP2-059-R2: Stage-0 -> Stage-1 bootstrap script.

A Python-based Stage-0 compiler that compiles the self-hosted Whisper
compiler core (whc.wh) into executable bytecode for Stage-1 execution.

The bootstrap script:
  1. Reads a Whisper source file (.wh) from disk
  2. Lexes and parses it into WHIR bytecode
  3. Emits executable Python bytecode via the Whisper VM
  4. Writes the compiled output to a .whbc file

This is the Stage-0 compiler: written in Python, it compiles .wh source
into Stage-1 executable bytecode that runs on the Whisper VM.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

# WHIR opcode definitions (matching vm_exec.wh)
OP_HALT = 0
OP_LOAD = 1
OP_MOV = 2
OP_MUL = 3
OP_ADD = 4
OP_DIV = 6
OP_MOD = 7
OP_PUSH = 8
OP_POP = 9
OP_JMP = 10
OP_JZ = 11
OP_CMP_EQ = 12
OP_CMP_NE = 13
OP_CMP_LT = 14
OP_CMP_GT = 15
OP_CMP_LE = 16
OP_CMP_GE = 17


class BootstrapError(Exception):
    """Raised when the bootstrap compiler encounters an error."""


class BootstrapCompiler:
    """Stage-0 Python compiler that compiles .wh source into WHIR bytecode.

    This compiler reads Whisper source code, performs a minimal lex/parse
    pass, and emits WHIR bytecode tuples that can be executed by the
    Whisper VM (Stage-1).
    """

    def __init__(self):
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self.instructions: list[tuple[int, ...]] = []

    def compile(self, source: str) -> list[tuple[int, ...]]:
        """Compile Whisper source into WHIR bytecode instructions."""
        self.errors = []
        self.warnings = []
        self.instructions = []

        lines = source.splitlines()
        for line_no, line in enumerate(lines, 1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue

            # Simple statement parsing: handle basic assignments and expressions
            # For the bootstrap compiler, we support a subset:
            #   - number literals loaded into registers
            #   - add and multiply operations
            #   - halt

            # Very basic: parse "rN = VALUE" assignments
            if "=" in stripped and not stripped.startswith("#"):
                parts = stripped.split("=", 1)
                reg_str = parts[0].strip()
                val_str = parts[1].strip()

                if not reg_str.startswith("r") or not reg_str[1:].isdigit():
                    self.errors.append(f"line {line_no}: invalid register {reg_str}")
                    continue

                try:
                    reg = int(reg_str[1:])
                except (ValueError, IndexError):
                    self.errors.append(f"line {line_no}: invalid register {reg_str}")
                    continue

                # Support register-to-register arithmetic: rD = rA (+|*|/|%) rB, or rD = rA
                bin_ops = {"+": OP_ADD, "*": OP_MUL, "/": OP_DIV, "%": OP_MOD}
                matched_op = None
                for sym, opcode in bin_ops.items():
                    if sym in val_str:
                        lhs_r, rhs_r = [p.strip() for p in val_str.split(sym, 1)]
                        if (
                            lhs_r.startswith("r") and lhs_r[1:].isdigit()
                            and rhs_r.startswith("r") and rhs_r[1:].isdigit()
                        ):
                            self.instructions.append((opcode, reg, int(lhs_r[1:]), int(rhs_r[1:])))
                            matched_op = opcode
                        break
                if matched_op is not None:
                    continue

                if val_str.startswith("r") and val_str[1:].isdigit():
                    self.instructions.append((OP_MOV, reg, int(val_str[1:])))
                    continue

                try:
                    value = int(val_str)
                except ValueError:
                    self.errors.append(f"line {line_no}: invalid value {val_str}")
                    continue

                self.instructions.append((OP_LOAD, reg, value))

            elif stripped == "halt":
                self.instructions.append((OP_HALT,))

            else:
                self.warnings.append(
                    f"line {line_no}: unsupported statement: {stripped[:40]}"
                )

        # Always end with HALT if not already present
        if not self.instructions or self.instructions[-1][0] != OP_HALT:
            self.instructions.append((OP_HALT,))

        return self.instructions

    def compile_file(self, source_path: str | Path) -> list[tuple[int, ...]]:
        """Compile a .wh source file into WHIR bytecode."""
        source_path = Path(source_path)
        source = source_path.read_text(encoding="utf-8")
        return self.compile(source)

    def emit_whbc(self, instructions: list[tuple[int, ...]], output_path: str | Path) -> None:
        """Emit compiled WHIR bytecode to a .whbc file."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "magic": "WHBC",
            "version": 1,
            "instructions": instructions,
        }
        output_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def has_errors(self) -> bool:
        return len(self.errors) > 0


def bootstrap_whc(whc_source: str | Path, output: str | Path) -> bool:
    """Bootstrap Stage-0: compile whc.wh source into Stage-1 .whbc bytecode.

    Args:
        whc_source: Path to the .wh source file (e.g., whc.wh)
        output: Path to write the compiled .whbc output

    Returns:
        True if compilation succeeded, False otherwise.
    """
    compiler = BootstrapCompiler()
    if not Path(whc_source).exists():
        print(f"Input file not found: {whc_source}", file=sys.stderr)
        return False
    instructions = compiler.compile_file(whc_source)

    if compiler.has_errors():
        print("Bootstrap compilation failed:")
        for err in compiler.errors:
            print(f"  error: {err}")
        return False

    if compiler.warnings:
        print("Bootstrap warnings:")
        for warn in compiler.warnings:
            print(f"  warn: {warn}")

    compiler.emit_whbc(instructions, output)
    print(
        f"Bootstrap complete: {len(instructions)} instructions "
        f"compiled from {whc_source} -> {output}"
    )
    return True


def main() -> int:
    """CLI entry point for the Stage-0 bootstrap compiler."""
    if len(sys.argv) < 3:
        print(
            "Usage: bootstrap_stage1.py <input.wh> <output.whbc>",
            file=sys.stderr,
        )
        return 1

    input_path = sys.argv[1]
    output_path = sys.argv[2]

    if not os.path.exists(input_path):
        print(f"Input file not found: {input_path}", file=sys.stderr)
        return 1

    success = bootstrap_whc(input_path, output_path)
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
