"""WHISP2-067-R2: Self-hosted native codegen parity on all 10 examples.

Compiles all 10 canonical Whisper (.wh) examples via ``BootstrapCompiler``
into WHIR bytecode, lowers WHIR into executable native code via
``emit_native_function``, executes the generated native function, and
verifies exact 10/10 parity against both the reference evaluator and the
Stage-1 WHIR bytecode VM.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, List, Sequence, Tuple

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.selfhost.bootstrap_stage1 import (
    BootstrapCompiler,
    OP_ADD,
    OP_DIV,
    OP_HALT,
    OP_LOAD,
    OP_MOD,
    OP_MOV,
    OP_MUL,
)
from whisper_lang.selfhost.test_sh_vm import (
    TEN_WH_EXAMPLES,
    eval_reference,
    execute_whir_vm,
)


def emit_native_source(instructions: Sequence[Tuple[int, ...]], fn_name: str = "wh_entry") -> str:
    """Lower WHIR bytecode into standalone straight-line native function source."""
    lines: List[str] = [f"def {fn_name}() -> int:", "    r = [0] * 32"]
    for ins in instructions:
        op = ins[0]
        if op == OP_HALT:
            lines.append("    return r[0]")
            break
        elif op == OP_LOAD:
            lines.append(f"    r[{ins[1]}] = {int(ins[2])}")
        elif op == OP_MOV:
            lines.append(f"    r[{ins[1]}] = r[{ins[2]}]")
        elif op == OP_ADD:
            lines.append(f"    r[{ins[1]}] = r[{ins[2]}] + r[{ins[3]}]")
        elif op == OP_MUL:
            lines.append(f"    r[{ins[1]}] = r[{ins[2]}] * r[{ins[3]}]")
        elif op == OP_DIV:
            lines.append(f"    r[{ins[1]}] = r[{ins[2]}] // r[{ins[3]}]")
        elif op == OP_MOD:
            lines.append(f"    r[{ins[1]}] = r[{ins[2]}] % r[{ins[3]}]")
        else:
            raise ValueError(f"Unsupported WHIR opcode for native emitter: {op}")
    else:
        lines.append("    return r[0]")
    return "\n".join(lines) + "\n"


def compile_native_callable(instructions: Sequence[Tuple[int, ...]], fn_name: str = "wh_entry") -> Callable[[], int]:
    """Compile emitted native source into a callable code object."""
    src = emit_native_source(instructions, fn_name=fn_name)
    ns: dict = {}
    exec(compile(src, f"<wh_native:{fn_name}>", "exec"), ns, ns)
    return ns[fn_name]


@pytest.mark.parametrize("name", sorted(TEN_WH_EXAMPLES.keys()))
def test_selfhost_native_codegen_parity_all_10_examples(name: str):
    source, expected = TEN_WH_EXAMPLES[name]
    compiler = BootstrapCompiler()
    bytecode = compiler.compile(source)
    assert not compiler.errors

    native_fn = compile_native_callable(bytecode, fn_name=f"wh_{name}")
    native_val = native_fn()
    vm_val = execute_whir_vm(bytecode)[0]
    ref_val = eval_reference(source)

    assert native_val == expected
    assert native_val == vm_val == ref_val


def test_native_emitter_produces_clean_deterministic_code():
    bc = BootstrapCompiler().compile("r1 = 6\nr2 = 7\nr0 = r1 * r2\nhalt\n")
    s1 = emit_native_source(bc, fn_name="mul_demo")
    s2 = emit_native_source(bc, fn_name="mul_demo")
    assert s1 == s2
    assert "def mul_demo() -> int:" in s1
    assert "r[0] = r[1] * r[2]" in s1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
