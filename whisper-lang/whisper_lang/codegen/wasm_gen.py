"""Numeric WIR-to-WebAssembly backend, using a CFG dispatch loop.

Supports i32/i64, f32/f64, Bool, Unit, calls, branches and parallel SSA phi
assignment. Heap/strings/imports/casts/switch are explicitly outside this alpha.
Binary assembly and validation require requirements-wasm.txt; WAT emission
itself uses only Python and the project's WIR definitions.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from whisper_lang.ir.wir import (
    BoolType, Constant, FloatType, Function, Instruction, IntType, Module,
    Operand, UnitType, WirType,
)


class WasmError(ValueError):
    pass


def _wasm_type(ty: WirType) -> str:
    if isinstance(ty, BoolType):
        return "i32"
    if isinstance(ty, IntType) and ty.bits in (32, 64):
        return f"i{ty.bits}"
    if isinstance(ty, FloatType) and ty.bits in (32, 64):
        return f"f{ty.bits}"
    if isinstance(ty, UnitType):
        return ""
    raise WasmError(f"unsupported WebAssembly alpha type: {ty}")


def _quoted(text: str) -> str:
    return '"' + "".join(f"\\{byte:02x}" for byte in text.encode("utf-8")) + '"'


class _FunctionEmitter:
    def __init__(self, fn: Function, functions: dict[str, Function], ids: dict[str, int]):
        self.fn, self.functions, self.ids = fn, functions, ids
        self.blocks = {block.label: index for index, block in enumerate(fn.blocks)}
        self.values: dict[str, tuple[WirType, str, int | None, int]] = {}
        self.phi_temps: dict[str, str] = {}
        if fn.is_declaration or not fn.blocks:
            raise WasmError(f"{fn.name}: external or empty functions are unsupported")
        if len(self.blocks) != len(fn.blocks):
            raise WasmError(f"{fn.name}: duplicate block labels")
        _wasm_type(fn.ret_type)
        for param in fn.params:
            self._define(param, param.ty, None, -1)
        for block_index, block in enumerate(fn.blocks):
            if block.terminator is None:
                raise WasmError(f"{fn.name}.{block.label}: missing terminator")
            seen_non_phi = False
            for index, instruction in enumerate(block.instructions):
                if instruction.is_terminator:
                    raise WasmError("terminator must occupy the block terminator slot")
                if instruction.op == "phi":
                    if seen_non_phi:
                        raise WasmError("phi instructions must precede other instructions")
                    if instruction.result is None:
                        raise WasmError("phi requires a result")
                    self.phi_temps[instruction.result.name] = f"$p{len(self.phi_temps)}"
                else:
                    seen_non_phi = True
                if instruction.result is not None:
                    ty = instruction.ty if instruction.ty is not None else instruction.result.ty
                    self._define(instruction.result, ty, block_index, index)
        self._validate_cfg()

    def _define(self, value: Operand, ty: WirType | None, block: int | None, index: int) -> None:
        if not value.name or value.name in self.values or ty is None or not _wasm_type(ty):
            raise WasmError(f"invalid or duplicate typed SSA definition: {value.name}")
        if value.ty is not None and value.ty != ty:
            raise WasmError(f"SSA result type mismatch: {value.name}")
        self.values[value.name] = (ty, f"$v{len(self.values)}", block, index)

    def _type(self, value) -> WirType:
        if isinstance(value, Constant):
            _wasm_type(value.ty)
            return value.ty
        if isinstance(value, Operand):
            if value.name not in self.values:
                raise WasmError(f"undefined SSA operand: {value.name}")
            ty = self.values[value.name][0]
            if value.ty is not None and value.ty != ty:
                raise WasmError(f"SSA operand type mismatch: {value.name}")
            return ty
        raise WasmError("numeric arguments must be WIR constants or operands")

    def _value(self, value) -> str:
        ty = self._type(value)
        if isinstance(value, Operand):
            return f"(local.get {self.values[value.name][1]})"
        prefix = _wasm_type(ty)
        if isinstance(ty, BoolType):
            if type(value.value) is not bool:
                raise WasmError("Bool constant must contain a boolean")
            text = str(int(value.value))
        elif isinstance(ty, IntType):
            if type(value.value) is not int:
                raise WasmError("integer constant must contain an integer")
            minimum = -(1 << (ty.bits - 1)) if ty.signed else 0
            maximum = (1 << (ty.bits - int(ty.signed))) - 1
            if not minimum <= value.value <= maximum:
                raise WasmError("integer constant is outside its declared width")
            number = value.value
            if number >= 1 << (ty.bits - 1):
                number -= 1 << ty.bits
            text = str(number)
        elif isinstance(ty, FloatType):
            if type(value.value) not in (int, float) or not math.isfinite(value.value):
                raise WasmError("floating constant must be finite numeric data")
            text = repr(float(value.value))
        else:
            raise WasmError("Unit is not an expression value")
        return f"({prefix}.const {text})"

    def _target(self, label) -> int:
        if not isinstance(label, str) or label not in self.blocks:
            raise WasmError(f"unknown branch target: {label}")
        return self.blocks[label]

    def _validate_cfg(self) -> None:
        predecessors = {index: set() for index in self.blocks.values()}
        successors = {index: set() for index in self.blocks.values()}
        for index, block in enumerate(self.fn.blocks):
            term = block.terminator
            if term.result is not None:
                raise WasmError("terminators must not define SSA results")
            if term.op == "br" and len(term.args) == 1:
                targets = [self._target(term.args[0])]
            elif term.op == "cond_br" and len(term.args) == 3:
                if self._type(term.args[0]) != BoolType():
                    raise WasmError("conditional branch requires Bool")
                targets = [self._target(label) for label in term.args[1:]]
            elif term.op in ("ret", "unreachable"):
                targets = []
            else:
                raise WasmError(f"unsupported or malformed terminator: {term.op}")
            for target in targets:
                predecessors[target].add(index)
                successors[index].add(target)
        reachable, pending = set(), [0]
        while pending:
            current = pending.pop()
            if current not in reachable:
                reachable.add(current)
                pending.extend(successors[current])
        if reachable != set(successors):
            raise WasmError("remove unreachable WIR blocks before alpha code generation")
        dominators = {index: ({0} if index == 0 else set(reachable)) for index in reachable}
        changed = True
        while changed:
            changed = False
            for index in sorted(reachable - {0}):
                updated = {index} | set.intersection(*(dominators[p] for p in predecessors[index]))
                if updated != dominators[index]:
                    dominators[index] = updated
                    changed = True
        for block_index, block in enumerate(self.fn.blocks):
            for index, instruction in enumerate([*block.instructions, block.terminator]):
                if instruction.op == "phi":
                    labels = instruction.attrs.get("blocks")
                    if (block_index == 0 or not isinstance(labels, (list, tuple))
                            or len(labels) != len(instruction.args) or not labels
                            or len(set(labels)) != len(labels)
                            or {self._target(label) for label in labels} != predecessors[block_index]):
                        raise WasmError("phi needs one incoming value per predecessor in attrs['blocks']")
                    contexts = [(value, self._target(label), math.inf)
                                for value, label in zip(instruction.args, labels)]
                else:
                    contexts = [(value, block_index, index) for value in instruction.args
                                if isinstance(value, (Operand, Constant))]
                for value, context, position in contexts:
                    self._type(value)
                    if isinstance(value, Operand):
                        _ty, _local, definition, definition_index = self.values[value.name]
                        if definition is not None and (
                            definition not in dominators[context]
                            or (definition == context and definition_index >= position)
                        ):
                            raise WasmError(f"SSA use is not dominated by its definition: {value.name}")

    def _expression(self, instruction: Instruction) -> tuple[str, WirType]:
        args, op = instruction.args, instruction.op
        if op == "call":
            if not args or not isinstance(args[0], str):
                raise WasmError("call requires a function name followed by arguments")
            name = args[0].removeprefix("@")
            if name not in self.functions:
                raise WasmError(f"unknown callee: {name}")
            callee = self.functions[name]
            if len(args) - 1 != len(callee.params):
                raise WasmError("call argument count mismatch")
            for value, parameter in zip(args[1:], callee.params):
                if self._type(value) != parameter.ty:
                    raise WasmError("call argument type mismatch")
            values = " ".join(self._value(value) for value in args[1:])
            return f"(call $f{self.ids[name]}{' ' if values else ''}{values})", callee.ret_type
        if op in ("const", "move") and len(args) == 1:
            return self._value(args[0]), self._type(args[0])
        if op in ("neg", "not") and len(args) == 1:
            ty = self._type(args[0])
            value, prefix = self._value(args[0]), _wasm_type(ty)
            if op == "not" and isinstance(ty, BoolType):
                return f"(i32.eqz {value})", ty
            if op == "neg" and isinstance(ty, (IntType, FloatType)):
                if isinstance(ty, FloatType):
                    return f"({prefix}.neg {value})", ty
                return f"({prefix}.sub ({prefix}.const 0) {value})", ty
            raise WasmError(f"invalid unary operation: {op} {ty}")
        if len(args) != 2:
            raise WasmError(f"unsupported or malformed numeric instruction: {op}")
        ty = self._type(args[0])
        if self._type(args[1]) != ty:
            raise WasmError("binary operand types must match")
        prefix, suffix = _wasm_type(ty), ""
        comparisons = {"eq", "ne", "lt", "le", "gt", "ge"}
        if op in {"add", "sub", "mul", "div", "rem"}:
            if not isinstance(ty, (IntType, FloatType)) or (op == "rem" and isinstance(ty, FloatType)):
                raise WasmError(f"unsupported arithmetic: {op} {ty}")
            if isinstance(ty, IntType) and op in ("div", "rem"):
                suffix = "_s" if ty.signed else "_u"
        elif op in comparisons:
            if isinstance(ty, IntType) and op not in ("eq", "ne"):
                suffix = "_s" if ty.signed else "_u"
            elif isinstance(ty, BoolType) and op not in ("eq", "ne"):
                raise WasmError("Bool supports equality comparison only")
        elif op in ("and", "or", "xor", "shl", "shr"):
            if not isinstance(ty, (IntType, BoolType)) or (op in ("shl", "shr") and isinstance(ty, BoolType)):
                raise WasmError(f"unsupported bit operation: {op} {ty}")
            if op == "shr":
                suffix = "_s" if ty.signed else "_u"
        else:
            raise WasmError(f"unsupported numeric instruction: {op}")
        values = " ".join(self._value(value) for value in args)
        return f"({prefix}.{op}{suffix} {values})", BoolType() if op in comparisons else ty

    def _terminator(self, index: int, term: Instruction) -> list[str]:
        if term.op == "ret":
            if isinstance(self.fn.ret_type, UnitType):
                if term.args:
                    raise WasmError("Unit return cannot contain a value")
                return ["(return)"]
            if len(term.args) != 1 or self._type(term.args[0]) != self.fn.ret_type:
                raise WasmError("return type or arity mismatch")
            return [f"(return {self._value(term.args[0])})"]
        if term.op == "unreachable":
            if term.args:
                raise WasmError("unreachable takes no arguments")
            return ["(unreachable)"]
        if term.op == "br":
            pc = f"(i32.const {self._target(term.args[0])})"
        else:
            condition, yes, no = term.args
            pc = f"(if (result i32) {self._value(condition)} (then (i32.const {self._target(yes)})) (else (i32.const {self._target(no)})))"
        return [f"(local.set $pred (i32.const {index}))", f"(local.set $pc {pc})", "(br $dispatch)"]

    def emit(self) -> list[str]:
        header = f"(func $f{self.ids[self.fn.name]} (export {_quoted(self.fn.name)})"
        for parameter in self.fn.params:
            ty, local, _block, _index = self.values[parameter.name]
            header += f" (param {local} {_wasm_type(ty)})"
        result = _wasm_type(self.fn.ret_type)
        if result:
            header += f" (result {result})"
        lines = [header, "(local $pc i32)", "(local $pred i32)"]
        for ty, local, block, _index in self.values.values():
            if block is not None:
                lines.append(f"(local {local} {_wasm_type(ty)})")
        for name, temporary in self.phi_temps.items():
            lines.append(f"(local {temporary} {_wasm_type(self.values[name][0])})")
        lines.extend(["(local.set $pred (i32.const -1))", "(loop $dispatch"])
        for index, block in enumerate(self.fn.blocks):
            lines.append(f"(if (i32.eq (local.get $pc) (i32.const {index})) (then")
            phis = [instruction for instruction in block.instructions if instruction.op == "phi"]
            for phi in phis:
                ty = self.values[phi.result.name][0]
                if any(self._type(value) != ty for value in phi.args):
                    raise WasmError("phi incoming type mismatch")
                expression = self._value(phi.args[-1])
                for label, value in reversed(list(zip(phi.attrs["blocks"][:-1], phi.args[:-1]))):
                    expression = f"(if (result {_wasm_type(ty)}) (i32.eq (local.get $pred) (i32.const {self._target(label)})) (then {self._value(value)}) (else {expression}))"
                lines.append(f"(local.set {self.phi_temps[phi.result.name]} {expression})")
            for phi in phis:
                lines.append(f"(local.set {self.values[phi.result.name][1]} (local.get {self.phi_temps[phi.result.name]}))")
            for instruction in block.instructions:
                if instruction.op == "phi":
                    continue
                expression, ty = self._expression(instruction)
                if instruction.result is None:
                    if instruction.op != "call":
                        raise WasmError("numeric instruction requires an SSA result")
                    lines.append(f"(drop {expression})" if _wasm_type(ty) else expression)
                else:
                    if self.values[instruction.result.name][0] != ty:
                        raise WasmError("instruction result type mismatch")
                    lines.append(f"(local.set {self.values[instruction.result.name][1]} {expression})")
            lines.extend(self._terminator(index, block.terminator))
            lines.append("))")
        lines.extend(["(unreachable)", ")", "(unreachable)", ")"])
        return lines


def generate_wat(module: Module, *, entrypoints=None) -> str:
    if entrypoints is not None:
        from whisper_lang.codegen.dce_pass import eliminate_wir
        module = eliminate_wir(module, entrypoints=entrypoints).module
    if not isinstance(module, Module) or not module.functions:
        raise WasmError("expected a nonempty WIR Module")
    if module.globals or module.structs:
        raise WasmError("globals and struct layouts are outside the numeric alpha")
    functions = {function.name: function for function in module.functions.values()}
    if len(functions) != len(module.functions):
        raise WasmError("duplicate function names")
    ids = {name: index for index, name in enumerate(functions)}
    lines = ["(module"]
    for function in functions.values():
        lines.extend("  " + line for line in _FunctionEmitter(function, functions, ids).emit())
    lines.append(")")
    return "\n".join(lines) + "\n"


def generate_wasm(module: Module, *, entrypoints=None) -> bytes:
    try:
        import wasmtime
    except ModuleNotFoundError as exc:
        if exc.name != "wasmtime":
            raise
        raise WasmError("binary assembly requires installing requirements-wasm.txt") from exc
    data = bytes(wasmtime.wat2wasm(generate_wat(module, entrypoints=entrypoints)))
    wasmtime.Module.validate(wasmtime.Engine(), data)
    return data


emit_wat = generate_wat
emit_wasm = generate_wasm


def main() -> int:
    import pytest

    rc = pytest.main([str(Path(__file__).resolve().parents[2] / "tests" / "test_whisp_067_wasm_gen.py"), "-q"])
    if rc == 0:
        print("WHISP067_WASM_OK")
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
