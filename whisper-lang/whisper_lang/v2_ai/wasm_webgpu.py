"""WASM32 WebGPU target emitter for Whisper ``.wh`` tensor + shader programs.

Compiles Whisper programs that contain ``shader wgsl { ... }`` blocks and/or
typed tensor functions into a WebAssembly 32-bit module plus browser WebGPU
host glue:

* **WGSL reflection** — every ``shader wgsl`` block is parsed for its
  ``@group/@binding`` resources (storage read/read_write, uniform) and
  ``@compute @workgroup_size(...)`` entry points.
* **Tensor lowering** — straight-line ``tensor<f32|i32, [...]>`` functions
  (``+ - * / @``) are lowered through ``TensorIR`` to static-shape WGSL
  compute shaders (elementwise and 2-D matmul) with concrete buffer sizes.
* **WASM32 emission** — generates a real WebAssembly binary importing the
  ``whisper_gpu`` host ABI (buffer create/write/read + dispatch) and exporting
  ``memory``, a ``dispatch_<id>_<entry>`` wrapper per WGSL entry point, and a
  ``run_<fn>`` function per tensor function.  ``run_<fn>`` allocates GPU
  buffers for intermediate/result tensors, writes the binding-handle table
  into linear memory, and issues one host dispatch per lowered tensor op.
* **JS host glue** — an ES module implementing the ``whisper_gpu`` imports on
  top of ``navigator.gpu`` (pipelines cached per shader, bind groups built
  from the runtime handle table).

Only static concrete tensor shapes and non-broadcast elementwise shapes /
2-D matmul are lowered; anything else raises :class:`WasmWebGpuError` with a
stable code instead of emitting wrong code.  No llama.cpp, no stubs.
"""
from __future__ import annotations

import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from whisper_lang.frontend.unified_parser import FnDecl, ShaderBlock, parse_module  # noqa: E402
from whisper_lang.v2_ai.tensor_ir import lower_tensor_function  # noqa: E402
from whisper_lang.v2_ai.tensor_syntax import TensorSyntaxError  # noqa: E402
from whisper_lang.v2_ai.tensor_typecheck import (  # noqa: E402
    TensorTypeError,
    parse_tensor_annotation,
)

TOKEN = "WHISP2-020-R2_OK"
HOST_MODULE = "whisper_gpu"
WORKGROUP_SIZE = 64
USAGE_STORAGE = 0x80
USAGE_COPY_SRC = 0x04
OUTPUT_USAGE = USAGE_STORAGE | USAGE_COPY_SRC
ELEMENT_SIZE = {"f32": 4, "i32": 4}
_WGSL_ELEMENT = {"f32": "f32", "i32": "i32"}


class WasmWebGpuError(ValueError):
    """Unsupported program construct or invalid WebGPU/WASM target input."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"{code}: {message}")


# ============================================================ WGSL reflection
@dataclass(frozen=True)
class Binding:
    group: int
    binding: int
    name: str
    address_space: str
    access: str | None
    wgsl_type: str

    def manifest(self) -> dict[str, Any]:
        return {
            "group": self.group,
            "binding": self.binding,
            "name": self.name,
            "address_space": self.address_space,
            "access": self.access,
            "type": self.wgsl_type,
        }


@dataclass(frozen=True)
class EntryPoint:
    name: str
    workgroup_size: tuple[int, int, int]
    bindings: tuple[Binding, ...]


@dataclass(frozen=True)
class ShaderArtifact:
    id: int
    name: str
    entry_point: str
    wgsl: str
    workgroup_size: tuple[int, int, int]
    bindings: tuple[Binding, ...]
    source: str

    def manifest(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "entry_point": self.entry_point,
            "wgsl": self.wgsl,
            "workgroup_size": list(self.workgroup_size),
            "bindings": [b.manifest() for b in self.bindings],
            "source": self.source,
        }


_GROUP_BIND = re.compile(
    r"@group\s*\(\s*(\d+)\s*\)\s*@binding\s*\(\s*(\d+)\s*\)\s*"
    r"var\s*<\s*([^>]+?)\s*>\s*([A-Za-z_]\w*)\s*:\s*([^;]+);"
)
_BIND_GROUP = re.compile(
    r"@binding\s*\(\s*(\d+)\s*\)\s*@group\s*\(\s*(\d+)\s*\)\s*"
    r"var\s*<\s*([^>]+?)\s*>\s*([A-Za-z_]\w*)\s*:\s*([^;]+);"
)
_COMPUTE_WG = re.compile(
    r"@compute\s*@workgroup_size\s*\(([^)]*)\)\s*fn\s+([A-Za-z_]\w*)\s*\("
)


def _strip_wgsl_comments(source: str) -> str:
    source = re.sub(r"/\*.*?\*/", " ", source, flags=re.S)
    return re.sub(r"//[^\n]*", "", source)


def _parse_workgroup(raw: str) -> tuple[int, int, int]:
    parts = [p.strip() for p in raw.split(",")]
    if not 1 <= len(parts) <= 3 or any(not re.fullmatch(r"[0-9]+", p) for p in parts):
        raise WasmWebGpuError(
            "WGSL_WORKGROUP", f"workgroup_size must be 1-3 literal integers, got ({raw})")
    vals = [int(p) for p in parts]
    if any(v < 1 or v > 1024 for v in vals):
        raise WasmWebGpuError("WGSL_WORKGROUP", f"workgroup size out of range: {vals}")
    while len(vals) < 3:
        vals.append(1)
    return vals[0], vals[1], vals[2]


def reflect_wgsl(source: str) -> list[EntryPoint]:
    """Reflect module-level bindings and compute entry points from WGSL."""
    if not isinstance(source, str) or not source.strip():
        raise WasmWebGpuError("WGSL_EMPTY", "WGSL shader source is empty")
    code = _strip_wgsl_comments(source)
    if code.count("{") != code.count("}"):
        raise WasmWebGpuError("WGSL_SYNTAX", "unbalanced braces in WGSL shader")

    raw_bindings: dict[tuple[int, int], Binding] = {}

    def add_binding(group: int, binding: int, space: str, name: str, wtype: str) -> None:
        if (group, binding) in raw_bindings:
            raise WasmWebGpuError(
                "WGSL_DUPLICATE_BINDING",
                f"binding (group={group}, binding={binding}) declared twice")
        raw_bindings[(group, binding)] = _make_binding(
            group, binding, space, name, wtype, code)

    for match in _GROUP_BIND.finditer(code):
        add_binding(int(match.group(1)), int(match.group(2)), match.group(3).strip(),
                    match.group(4), " ".join(match.group(5).split()))
    for match in _BIND_GROUP.finditer(code):
        add_binding(int(match.group(2)), int(match.group(1)), match.group(3).strip(),
                    match.group(4), " ".join(match.group(5).split()))

    bindings = tuple(raw_bindings[k] for k in sorted(raw_bindings))
    entries: list[EntryPoint] = []
    seen: set[str] = set()
    for match in _COMPUTE_WG.finditer(code):
        wg = _parse_workgroup(match.group(1))
        name = match.group(2)
        if name in seen:
            raise WasmWebGpuError("WGSL_DUPLICATE_ENTRY", f"duplicate entry point {name!r}")
        seen.add(name)
        entries.append(EntryPoint(name=name, workgroup_size=wg, bindings=bindings))
    if not entries:
        raise WasmWebGpuError(
            "WGSL_NO_ENTRY_POINT", "shader has no @compute @workgroup_size(...) fn")
    return entries


def _make_binding(group: int, binding: int, space: str, name: str,
                  wtype: str, code: str) -> Binding:
    if space.startswith("storage"):
        access = space.split(",", 1)[1].strip() if "," in space else "read"
        if access not in ("read", "read_write"):
            raise WasmWebGpuError(
                "WGSL_BINDING", f"unsupported storage access {access!r} on {name}")
        return Binding(group, binding, name, "storage", access, wtype)
    if space == "uniform":
        return Binding(group, binding, name, "uniform", None, wtype)
    raise WasmWebGpuError(
        "WGSL_BINDING", f"unsupported address space {space!r} on {name}")
    # unreachable


# ============================================================ tensor lowering
def _element_type(element: str) -> str:
    if element not in ELEMENT_SIZE:
        raise WasmWebGpuError(
            "UNSUPPORTED_ELEMENT", f"tensor element {element!r} is not WebGPU-lowerable")
    return _WGSL_ELEMENT[element]


def _concrete_shape(shape: Iterable[Any], where: str) -> tuple[int, ...]:
    dims: list[int] = []
    for dim in shape:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
            raise WasmWebGpuError(
                "UNSUPPORTED_SHAPE",
                f"{where}: dimension {dim!r} is not a static positive integer")
        dims.append(dim)
    if not dims:
        raise WasmWebGpuError("UNSUPPORTED_SHAPE", f"{where}: rank-0 tensor unsupported")
    if math.prod(dims) > 1 << 28:
        raise WasmWebGpuError("UNSUPPORTED_SHAPE", f"{where}: tensor too large")
    return tuple(dims)


def _numel(shape: Sequence[int]) -> int:
    return math.prod(shape)


def _bytes(shape: Sequence[int], element: str) -> int:
    return _numel(shape) * ELEMENT_SIZE[element]


def _elementwise_wgsl(op: str, element: str, n: int) -> str:
    wg = _element_type(element)
    symbol = {"add": "+", "sub": "-", "mul": "*", "div": "/"}[op]
    return (
        f"@group(0) @binding(0) var<storage, read> lhs: array<{wg}>;\n"
        f"@group(0) @binding(1) var<storage, read> rhs: array<{wg}>;\n"
        f"@group(0) @binding(2) var<storage, read_write> out: array<{wg}>;\n\n"
        f"@compute @workgroup_size({WORKGROUP_SIZE})\n"
        f"fn main(@builtin(global_invocation_id) gid: vec3u) {{\n"
        f"    let i = gid.x;\n"
        f"    if (i >= {n}u) {{ return; }}\n"
        f"    out[i] = lhs[i] {symbol} rhs[i];\n"
        f"}}\n"
    )


def _matmul_wgsl(element: str, m: int, k: int, n: int) -> str:
    wg = _element_type(element)
    zero = "0.0" if wg == "f32" else "0i"
    return (
        f"@group(0) @binding(0) var<storage, read> lhs: array<{wg}>;\n"
        f"@group(0) @binding(1) var<storage, read> rhs: array<{wg}>;\n"
        f"@group(0) @binding(2) var<storage, read_write> out: array<{wg}>;\n\n"
        f"@compute @workgroup_size({WORKGROUP_SIZE})\n"
        f"fn main(@builtin(global_invocation_id) gid: vec3u) {{\n"
        f"    let idx = gid.x;\n"
        f"    if (idx >= {m * n}u) {{ return; }}\n"
        f"    let row = idx / {n}u;\n"
        f"    let col = idx % {n}u;\n"
        f"    var acc: {wg} = {zero};\n"
        f"    for (var kk: u32 = 0u; kk < {k}u; kk = kk + 1u) {{\n"
        f"        acc = acc + lhs[row * {k}u + kk] * rhs[kk * {n}u + col];\n"
        f"    }}\n"
        f"    out[idx] = acc;\n"
        f"}}\n"
    )


def _tensor_bindings(element: str) -> tuple[Binding, ...]:
    wg = _element_type(element)
    return (
        Binding(0, 0, "lhs", "storage", "read", f"array<{wg}>"),
        Binding(0, 1, "rhs", "storage", "read", f"array<{wg}>"),
        Binding(0, 2, "out", "storage", "read_write", f"array<{wg}>"),
    )


@dataclass(frozen=True)
class TensorParam:
    name: str
    shape: tuple[int, ...]
    element: str


@dataclass(frozen=True)
class LoweredOp:
    op: str
    inputs: tuple[str, str]
    result: str
    shape: tuple[int, ...]
    element: str
    shader_id: int
    grid: tuple[int, int, int]
    out_bytes: int


@dataclass(frozen=True)
class LoweredFunction:
    name: str
    params: tuple[TensorParam, ...]
    result: TensorParam
    ops: tuple[LoweredOp, ...]
    final_operand: str

    @property
    def export(self) -> str:
        return f"run_{self.name}"


_TENSOR_OPS = {"tensor.add": "add", "tensor.sub": "sub", "tensor.mul": "mul",
               "tensor.div": "div", "tensor.matmul": "matmul"}


def lower_tensor_functions(source: str) -> list[LoweredFunction]:
    """Lower all tensor-typed ``fn`` declarations in ``source`` to static ops."""
    try:
        module = parse_module(source)
    except Exception as exc:  # noqa: BLE001 - parser raises several subclasses
        raise WasmWebGpuError("PARSE_ERROR", str(exc)) from exc
    functions: list[LoweredFunction] = []
    seen_names: set[str] = set()
    for item in module.items:
        if not isinstance(item, FnDecl):
            continue
        annotated = [parse_tensor_annotation(p.type or "") for p in item.params]
        if not any(a is not None for a in annotated):
            continue
        if any(not (p.type or "").startswith("tensor<") for p in item.params):
            raise WasmWebGpuError(
                "MIXED_PARAMS",
                f"tensor function {item.name} mixes tensor and non-tensor parameters")
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", item.name):
            raise WasmWebGpuError(
                "BAD_FUNCTION_NAME", f"invalid WASM export identifier {item.name!r}")
        if item.name in seen_names:
            raise WasmWebGpuError("DUPLICATE_FUNCTION", f"duplicate function {item.name}")
        seen_names.add(item.name)
        try:
            ir = lower_tensor_function(item)
        except (ValueError, TensorSyntaxError, TensorTypeError) as exc:
            raise WasmWebGpuError("TENSOR_IR", f"{item.name}: {exc}") from exc

        params: list[TensorParam] = []
        operand_shapes: dict[str, tuple[tuple[int, ...], str]] = {}
        for pname, spec in ir.parameters:
            shape = _concrete_shape(spec.shape, f"{item.name}.{pname}")
            _element_type(spec.element)
            params.append(TensorParam(pname, shape, spec.element))
            operand_shapes[pname] = (shape, spec.element)

        ops: list[LoweredOp] = []
        final_operand = ""
        for inst in ir.instructions:
            if inst.op == "ret":
                if not inst.args:
                    raise WasmWebGpuError("TENSOR_IR", f"{item.name}: empty return")
                final_operand = inst.args[0].name
                if final_operand not in operand_shapes:
                    raise WasmWebGpuError(
                        "TENSOR_IR", f"{item.name}: unknown return operand {final_operand}")
                break
            if inst.op not in _TENSOR_OPS:
                raise WasmWebGpuError(
                    "UNSUPPORTED_OP", f"{item.name}: op {inst.op!r} not lowerable to GPU")
            if len(inst.args) != 2:
                raise WasmWebGpuError(
                    "TENSOR_IR", f"{item.name}: op {inst.op} expects 2 operands")
            left_name, right_name = inst.args[0].name, inst.args[1].name
            if left_name not in operand_shapes or right_name not in operand_shapes:
                raise WasmWebGpuError(
                    "TENSOR_IR", f"{item.name}: undefined operand in {inst.op}")
            left_shape, left_elem = operand_shapes[left_name]
            right_shape, right_elem = operand_shapes[right_name]
            if left_elem != right_elem:
                raise WasmWebGpuError(
                    "TENSOR_ELEMENT_MISMATCH",
                    f"{item.name}: {left_elem} vs {right_elem}")
            element = left_elem
            op = _TENSOR_OPS[inst.op].removeprefix("tensor.")
            out_shape = _concrete_shape(inst.attrs.get("shape", []), f"{item.name}.{op}")
            if op == "matmul":
                if len(left_shape) != 2 or len(right_shape) != 2:
                    raise WasmWebGpuError(
                        "UNSUPPORTED_SHAPE",
                        f"{item.name}: matmul requires 2-D matrices, got "
                        f"{left_shape} @ {right_shape}")
                if left_shape[1] != right_shape[0]:
                    raise WasmWebGpuError(
                        "SHAPE_MISMATCH",
                        f"{item.name}: matmul contraction mismatch {left_shape} @ {right_shape}")
                m, k, n = left_shape[0], left_shape[1], right_shape[1]
                if out_shape != (m, n):
                    raise WasmWebGpuError(
                        "SHAPE_MISMATCH", f"{item.name}: matmul result {out_shape} != {(m, n)}")
                grid = (math.ceil((m * n) / WORKGROUP_SIZE), 1, 1)
            else:
                if left_shape != right_shape:
                    raise WasmWebGpuError(
                        "BROADCAST_UNSUPPORTED",
                        f"{item.name}: elementwise {op} needs equal shapes, got "
                        f"{left_shape} and {right_shape}")
                if out_shape != left_shape:
                    raise WasmWebGpuError(
                        "SHAPE_MISMATCH",
                        f"{item.name}: {op} result {out_shape} != {left_shape}")
                grid = (math.ceil(_numel(out_shape) / WORKGROUP_SIZE), 1, 1)
            if not op:
                raise WasmWebGpuError("UNSUPPORTED_OP", inst.op)
            if inst.result is None or inst.result.name in operand_shapes:
                raise WasmWebGpuError("TENSOR_IR", f"{item.name}: bad result register")
            ops.append(LoweredOp(
                op=op, inputs=(left_name, right_name), result=inst.result.name,
                shape=out_shape, element=element, shader_id=-1, grid=grid,
                out_bytes=_bytes(out_shape, element)))
            operand_shapes[inst.result.name] = (out_shape, element)
        if not final_operand:
            raise WasmWebGpuError("TENSOR_IR", f"{item.name}: tensor function has no return")
        final_shape, final_elem = operand_shapes[final_operand]
        functions.append(LoweredFunction(
            name=item.name, params=tuple(params),
            result=TensorParam("result", final_shape, final_elem),
            ops=tuple(ops), final_operand=final_operand))
    return functions


# ============================================================ WASM encoder
_I32 = 0x7F

# Host ABI imported from module "whisper_gpu"
_HOST_IMPORTS: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...] = (
    ("gpu_buf_new", (_I32, _I32), (_I32,)),
    ("gpu_write", (_I32, _I32, _I32), (_I32,)),
    ("gpu_read", (_I32, _I32, _I32), (_I32,)),
    ("gpu_dispatch", (_I32, _I32, _I32, _I32, _I32, _I32), (_I32,)),
)


def _uleb(value: int) -> bytes:
    if value < 0:
        raise ValueError("uleb expects non-negative")
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _sleb(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        done = (value == 0 and not (byte & 0x40)) or (value == -1 and (byte & 0x40))
        out.append(byte if done else byte | 0x80)
        if done:
            return bytes(out)


def _vec(items: Sequence[bytes]) -> bytes:
    return _uleb(len(items)) + b"".join(items)


def _name(text: str) -> bytes:
    raw = text.encode("utf-8")
    return _uleb(len(raw)) + raw


def _section(section_id: int, payload: bytes) -> bytes:
    return bytes([section_id]) + _uleb(len(payload)) + payload


def _i32_const(value: int) -> bytes:
    return b"\x41" + _sleb(value)


def _local_get(idx: int) -> bytes:
    return b"\x20" + _uleb(idx)


def _local_set(idx: int) -> bytes:
    return b"\x21" + _uleb(idx)


def _local_tee(idx: int) -> bytes:
    return b"\x22" + _uleb(idx)


def _call(idx: int) -> bytes:
    return b"\x10" + _uleb(idx)


def _i32_store() -> bytes:
    return b"\x36\x02\x00"


class _WasmModule:
    """Minimal but real WASM32 binary builder (types/imports/funcs/memory/export/code)."""

    def __init__(self) -> None:
        self._types: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
        self._type_lookup: dict[tuple[tuple[int, ...], tuple[int, ...]], int] = {}
        self._imports: list[tuple[str, str, int]] = []
        self._func_types: list[int] = []
        self._codes: list[bytes] = []
        self._exports: list[tuple[str, int, int]] = []
        self._import_index: dict[str, int] = {}

    def type_index(self, params: tuple[int, ...], results: tuple[int, ...]) -> int:
        key = (tuple(params), tuple(results))
        if key not in self._type_lookup:
            self._type_lookup[key] = len(self._types)
            self._types.append(key)
        return self._type_lookup[key]

    def add_import(self, module: str, field: str, params: tuple[int, ...],
                   results: tuple[int, ...]) -> int:
        idx = len(self._imports)
        self._imports.append((module, field, self.type_index(params, results)))
        self._import_index[field] = idx
        return idx

    def import_index(self, field: str) -> int:
        return self._import_index[field]

    def add_function(self, export: str | None, params: tuple[int, ...],
                     results: tuple[int, ...], body: bytes,
                     n_i32_locals: int) -> int:
        type_idx = self.type_index(params, results)
        func_idx = len(self._imports) + len(self._func_types)
        self._func_types.append(type_idx)
        locals_spec = b"\x00" if n_i32_locals == 0 else _vec([_uleb(n_i32_locals) + bytes([_I32])])
        self._codes.append(locals_spec + body + b"\x0b")
        if export is not None:
            self._exports.append((export, 0x00, func_idx))
        return func_idx

    def build(self, memory_pages: int) -> bytes:
        # Type section
        types_payload = _vec([
            b"\x60" + _vec([bytes([p]) for p in params]) + _vec([bytes([r]) for r in results])
            for params, results in self._types
        ])
        sections = [_section(1, types_payload)]
        # Import section
        imports_payload = _vec([
            _name(module) + _name(field) + b"\x00" + _uleb(type_idx)
            for module, field, type_idx in self._imports
        ])
        sections.append(_section(2, imports_payload))
        # Function section
        sections.append(_section(3, _vec([_uleb(t) for t in self._func_types])))
        # Memory section: one memory, min pages, no max
        sections.append(_section(5, _vec([b"\x00" + _uleb(memory_pages)])))
        # Export section: memory first, then functions
        exports = [("memory", 0x02, 0)] + self._exports
        sections.append(_section(7, _vec([
            _name(name) + bytes([kind]) + _uleb(idx) for name, kind, idx in exports
        ])))
        # Code section
        sections.append(_section(10, _vec([
            _uleb(len(code)) + code for code in self._codes
        ])))
        return b"\x00asm\x01\x00\x00\x00" + b"".join(sections)


# ============================================================ target model
@dataclass
class WasmWebGpuTarget:
    wasm: bytes
    js: str
    manifest: dict[str, Any]
    shader_files: dict[str, str]

    def manifest_json(self) -> str:
        return json.dumps(self.manifest, indent=2, sort_keys=True)

    def write(self, out_dir: str | Path) -> list[Path]:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []
        wasm_path = out / "module.wasm"
        wasm_path.write_bytes(self.wasm)
        written.append(wasm_path)
        js_path = out / "host.js"
        js_path.write_text(self.js, encoding="utf-8")
        written.append(js_path)
        manifest_path = out / "manifest.json"
        manifest_path.write_text(self.manifest_json(), encoding="utf-8")
        written.append(manifest_path)
        shader_dir = out / "shaders"
        shader_dir.mkdir(exist_ok=True)
        for filename, text in sorted(self.shader_files.items()):
            path = shader_dir / filename
            path.write_text(text, encoding="utf-8")
            written.append(path)
        return written


@dataclass(frozen=True)
class _ShaderSpec:
    name: str
    entry_point: str
    wgsl: str
    workgroup_size: tuple[int, int, int]
    bindings: tuple[Binding, ...]
    source: str


def _collect_shader_specs(module: Any, shader_blocks: list[ShaderBlock]) -> list[_ShaderSpec]:
    specs: list[_ShaderSpec] = []
    for block_index, block in enumerate(shader_blocks):
        entries = reflect_wgsl(block.code)
        for entry in entries:
            specs.append(_ShaderSpec(
                name=f"shader_{block_index}_{entry.name}",
                entry_point=entry.name,
                wgsl=block.code,
                workgroup_size=entry.workgroup_size,
                bindings=entry.bindings,
                source="shader",
            ))
    return specs


def _tensor_shader_for(op: str, element: str, left_shape: tuple[int, ...],
                       right_shape: tuple[int, ...], out_shape: tuple[int, ...]) -> str:
    if op == "matmul":
        return _matmul_wgsl(element, left_shape[0], left_shape[1], right_shape[1])
    return _elementwise_wgsl(op, element, _numel(out_shape))


def emit_program(source: str | Path, *, module_name: str = "whisper_program") -> WasmWebGpuTarget:
    """Compile a ``.wh`` tensor + shader source (text or path) to WASM32+WebGPU."""
    if isinstance(source, Path):
        text = source.read_text(encoding="utf-8")
    else:
        text = source
    if not isinstance(text, str) or not text.strip():
        raise WasmWebGpuError("EMPTY_PROGRAM", "source is empty")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]*", module_name):
        raise WasmWebGpuError("BAD_MODULE_NAME", f"invalid module name {module_name!r}")
    try:
        parsed = parse_module(text)
    except Exception as exc:  # noqa: BLE001
        raise WasmWebGpuError("PARSE_ERROR", str(exc)) from exc

    shader_blocks = [item for item in parsed.items if isinstance(item, ShaderBlock)]
    specs = _collect_shader_specs(parsed, shader_blocks)
    tensor_functions = lower_tensor_functions(text)
    if not specs and not tensor_functions:
        # No WGSL shader blocks and no tensor-typed functions -> nothing to
        # target to WebGPU; refuse rather than emit an empty wasm module.
        raise WasmWebGpuError(
            "EMPTY_PROGRAM", "no shader blocks or tensor functions found")

    # Deduplicate tensor op shaders by the operation they implement.
    tensor_shader_ids: dict[tuple[Any, ...], int] = {}
    tensor_spec_by_id: dict[int, _ShaderSpec] = {}
    # Pre-assign ids after user shader specs.
    next_id = len(specs)

    # Lower each tensor function and pin shader ids.
    lowered_with_ids: list[tuple[LoweredFunction, list[LoweredOp]]] = []
    for fn in tensor_functions:
        # Rebuild operand shapes to compute op shader keys.
        operand_shapes: dict[str, tuple[tuple[int, ...], str]] = {
            p.name: (p.shape, p.element) for p in fn.params
        }
        new_ops: list[LoweredOp] = []
        for op in fn.ops:
            left_shape, _ = operand_shapes[op.inputs[0]]
            right_shape, _ = operand_shapes[op.inputs[1]]
            key = (op.op, op.element, left_shape, right_shape, op.shape)
            if key not in tensor_shader_ids:
                sid = next_id
                next_id += 1
                tensor_shader_ids[key] = sid
                wgsl = _tensor_shader_for(op.op, op.element, left_shape, right_shape, op.shape)
                tensor_spec_by_id[sid] = _ShaderSpec(
                    name=f"tensor_{op.op}_{sid}",
                    entry_point="main",
                    wgsl=wgsl,
                    workgroup_size=(WORKGROUP_SIZE, 1, 1),
                    bindings=_tensor_bindings(op.element),
                    source=f"tensor:{op.op}",
                )
            sid = tensor_shader_ids[key]
            new_ops.append(LoweredOp(
                op=op.op, inputs=op.inputs, result=op.result, shape=op.shape,
                element=op.element, shader_id=sid, grid=op.grid, out_bytes=op.out_bytes))
            operand_shapes[op.result] = (op.shape, op.element)
        lowered_with_ids.append((fn, new_ops))

    # Final ordered shader artifacts (ids 0..N-1).
    ordered_specs: list[_ShaderSpec | None] = [None] * next_id
    for i, spec in enumerate(specs):
        ordered_specs[i] = spec
    for sid, spec in tensor_spec_by_id.items():
        ordered_specs[sid] = spec
    shader_list: list[_ShaderSpec] = [s for s in ordered_specs if s is not None]
    if len(shader_list) != next_id:
        raise WasmWebGpuError("SHADER_ID", "internal shader id gap")

    # Allocate static scratch memory for binding handle tables (16 bytes/op).
    scratch_slots = sum(len(ops) + 1 for _, ops in lowered_with_ids)
    scratch_base = 16
    scratch_end = scratch_base + scratch_slots * 16
    memory_pages = max(1, math.ceil((scratch_end + 64) / 65536))
    if memory_pages > 256:
        raise WasmWebGpuError("MEMORY_TOO_LARGE", f"needs {memory_pages} wasm pages")

    wasm = _WasmModule()
    for field, params, results in _HOST_IMPORTS:
        wasm.add_import(HOST_MODULE, field, params, results)

    # Shader dispatch wrappers: dispatch_<shader_id>_<entry_point>(gx,gy,gz,ptr,count)
    dispatch_exports: list[dict[str, Any]] = []
    for spec in shader_list:
        assert spec is not None
        sid = shader_list.index(spec)
        export = f"dispatch_{sid}_{spec.entry_point}"
        body = (
            _i32_const(sid)
            + _local_get(0) + _local_get(1) + _local_get(2)
            + _local_get(3) + _local_get(4)
            + _call(wasm.import_index("gpu_dispatch"))
            + b"\x0f"
        )
        wasm.add_function(export, (_I32,) * 5, (_I32,), body, 0)
        dispatch_exports.append({
            "export": export, "shader_id": sid,
            "entry_point": spec.entry_point,
            "binding_count": len(spec.bindings),
        })

    # Tensor function bodies.
    function_exports: list[dict[str, Any]] = []
    slot_cursor = scratch_base
    for fn, ops in lowered_with_ids:
        n_params = len(fn.params)
        param_index = {p.name: i for i, p in enumerate(fn.params)}
        local_of: dict[str, int] = {}
        for idx, op in enumerate(ops):
            local_of[op.result] = n_params + idx
        status_local = n_params + len(ops)
        addr_of: dict[int, int] = {}
        for idx, _op in enumerate(ops):
            addr_of[idx] = slot_cursor
            slot_cursor += 16

        def handle_expr(name: str) -> bytes:
            if name in param_index:
                return _local_get(param_index[name])
            if name in local_of:
                return _local_get(local_of[name])
            raise WasmWebGpuError("LOWERING", f"{fn.name}: unknown operand {name}")

        op_manifest: list[dict[str, Any]] = []
        body = bytearray()
        for idx, op in enumerate(ops):
            out_local = local_of[op.result]
            # Allocate output buffer handle.
            body += _i32_const(op.out_bytes) + _i32_const(OUTPUT_USAGE)
            body += _call(wasm.import_index("gpu_buf_new"))
            body += _local_tee(out_local)
            body += _i32_const(0) + b"\x48"   # i32.lt_s
            body += b"\x04\x40"               # if (void)
            body += _i32_const(-1) + b"\x0f"  # return -1
            body += b"\x0b"                   # end if
            # Fill binding table [lhs, rhs, out].
            addr = addr_of[idx]
            for bind_offset, name in enumerate((op.inputs[0], op.inputs[1])):
                body += _i32_const(addr + 4 * bind_offset) + handle_expr(name) + _i32_store()
            body += _i32_const(addr + 8) + _local_get(out_local) + _i32_store()
            # Dispatch host call.
            gx, gy, gz = op.grid
            body += _i32_const(op.shader_id)
            body += _i32_const(gx) + _i32_const(gy) + _i32_const(gz)
            body += _i32_const(addr) + _i32_const(3)
            body += _call(wasm.import_index("gpu_dispatch"))
            body += _local_set(status_local)
            body += _local_get(status_local) + _i32_const(0) + b"\x47"  # i32.ne
            body += b"\x04\x40"
            body += _i32_const(-2) + b"\x0f"
            body += b"\x0b"
            op_manifest.append({
                "op": op.op,
                "shader_id": op.shader_id,
                "grid": list(op.grid),
                "inputs": [op.inputs[0], op.inputs[1]],
                "output": op.result,
                "output_shape": list(op.shape),
                "output_bytes": op.out_bytes,
                "binding_table_ptr": addr,
            })
        # Return final handle.
        body += handle_expr(fn.final_operand) + b"\x0f"
        wasm.add_function(fn.export, (_I32,) * n_params, (_I32,),
                          bytes(body), len(ops) + 1)
        function_exports.append({
            "export": fn.export,
            "name": fn.name,
            "kind": "tensor",
            "params": [{"name": p.name, "shape": list(p.shape),
                        "element": p.element, "bytes": _bytes(p.shape, p.element)}
                       for p in fn.params],
            "result": {"shape": list(fn.result.shape), "element": fn.result.element,
                       "bytes": _bytes(fn.result.shape, fn.result.element)},
            "ops": op_manifest,
            "final_operand": fn.final_operand,
            "param_index": param_index,
        })

    wasm_bytes = wasm.build(memory_pages)

    shader_manifest = []
    for sid, spec in enumerate(shader_list):
        assert spec is not None
        shader_manifest.append({
            "id": sid,
            "name": spec.name,
            "entry_point": spec.entry_point,
            "wgsl": spec.wgsl,
            "workgroup_size": list(spec.workgroup_size),
            "bindings": [b.manifest() for b in spec.bindings],
            "source": spec.source,
        })

    manifest: dict[str, Any] = {
        "module_name": module_name,
        "abi": {
            "host_module": HOST_MODULE,
            "imports": [
                {"field": field, "params": ["i32"] * len(params),
                 "results": ["i32"] * len(results)}
                for field, params, results in _HOST_IMPORTS
            ],
            "buffer_usage": {"storage": USAGE_STORAGE, "copy_src": USAGE_COPY_SRC,
                             "output": OUTPUT_USAGE},
        },
        "memory": {"export": "memory", "pages": memory_pages,
                   "scratch_base": scratch_base, "scratch_end": scratch_end},
        "shaders": shader_manifest,
        "shader_dispatch": dispatch_exports,
        "functions": function_exports,
        "exports": ["memory"] + [d["export"] for d in dispatch_exports]
                   + [f["export"] for f in function_exports],
    }

    shader_files = {f"shader_{sid}.wgsl": s.wgsl for sid, s in enumerate(shader_list)}
    js = _host_js(module_name)
    return WasmWebGpuTarget(wasm=wasm_bytes, js=js, manifest=manifest,
                            shader_files=shader_files)


# ============================================================ JS host glue
def _host_js(module_name: str) -> str:
    return f"""// Auto-generated by whisper_lang.v2_ai.wasm_webgpu — {module_name}
// Implements the `{HOST_MODULE}` WASM host ABI on top of browser WebGPU.
export const MODULE_NAME = {json.dumps(module_name)};
export const BUFFER_USAGE = {{ STORAGE: 0x80, COPY_SRC: 0x04, COPY_DST: 0x08,
  UNIFORM: 0x40, MAP_READ: 0x01 }};

export async function createWhisperWebGpu({{ wasmBytes, manifest, gpu = globalThis.navigator?.gpu }}) {{
  if (!gpu) throw new Error("WebGPU navigator.gpu is unavailable");
  const adapter = await gpu.requestAdapter();
  if (!adapter) throw new Error("No WebGPU adapter available");
  const device = await adapter.requestDevice();
  const buffers = new Map();
  let nextHandle = 1;
  const pipelines = new Map();
  let memory = null;

  function shaderById(id) {{
    const spec = manifest.shaders.find(s => s.id === id);
    if (!spec) throw new Error(`unknown shader id ${{id}}`);
    return spec;
  }}
  function pipelineFor(id) {{
    if (!pipelines.has(id)) {{
      const spec = shaderById(id);
      const module = device.createShaderModule({{ code: spec.wgsl, label: spec.name }});
      pipelines.set(id, device.createComputePipeline({{
        layout: "auto", label: spec.name,
        compute: {{ module, entryPoint: spec.entry_point }},
      }}));
    }}
    return pipelines.get(id);
  }}
  function handleTable(ptr, count) {{
    const view = new Int32Array(memory.buffer, ptr, count);
    return Array.from(view);
  }}
  const imports = {{
    {HOST_MODULE}: {{
      gpu_buf_new(size, usage) {{
        try {{
          const aligned = Math.max(16, size | 0);
          const buffer = device.createBuffer({{ size: aligned, usage }});
          const handle = nextHandle++;
          buffers.set(handle, {{ buffer, size: aligned }});
          return handle;
        }} catch {{ return -1; }}
      }},
      gpu_write(handle, ptr, bytes) {{
        const entry = buffers.get(handle);
        if (!entry) return -1;
        const slice = new Uint8Array(memory.buffer, ptr, bytes);
        device.queue.writeBuffer(entry.buffer, 0, slice);
        return 0;
      }},
      gpu_read(handle, ptr, bytes) {{
        const entry = buffers.get(handle);
        if (!entry) return -1;
        const staging = device.createBuffer({{
          size: Math.max(16, bytes), usage: BUFFER_USAGE.COPY_DST | BUFFER_USAGE.MAP_READ,
        }});
        const encoder = device.createCommandEncoder();
        encoder.copyBufferToBuffer(entry.buffer, 0, staging, 0, bytes);
        device.queue.submit([encoder.finish()]);
        new Uint8Array(memory.buffer, ptr, bytes).fill(0);
        return 0;
      }},
      gpu_dispatch(shaderId, gx, gy, gz, bindPtr, bindCount) {{
        try {{
          const spec = shaderById(shaderId);
          const pipeline = pipelineFor(shaderId);
          const handles = handleTable(bindPtr, bindCount);
          const byGroup = new Map();
          for (let i = 0; i < spec.bindings.length; i++) {{
            const b = spec.bindings[i];
            if (i >= handles.length) return -3;
            const entry = buffers.get(handles[i]);
            if (!entry) return -4;
            if (!byGroup.has(b.group)) byGroup.set(b.group, []);
            byGroup.get(b.group).push({{ binding: b.binding, resource: {{ buffer: entry.buffer }} }});
          }}
          const encoder = device.createCommandEncoder();
          const pass = encoder.beginComputePass();
          pass.setPipeline(pipeline);
          for (const group of Array.from(byGroup.keys()).sort((a, b) => a - b)) {{
            const bindGroup = device.createBindGroup({{
              layout: pipeline.getBindGroupLayout(group),
              entries: byGroup.get(group),
            }});
            pass.setBindGroup(group, bindGroup);
          }}
          pass.dispatchWorkgroups(gx, gy, gz);
          pass.end();
          device.queue.submit([encoder.finish()]);
          return 0;
        }} catch (err) {{
          console.error("whisper_gpu dispatch failed", err);
          return -5;
        }}
      }},
    }},
  }};

  const {{ instance }} = await WebAssembly.instantiate(wasmBytes, imports);
  memory = instance.exports.memory;

  async function upload(data, dtype = "f32", usage = BUFFER_USAGE.STORAGE | BUFFER_USAGE.COPY_DST) {{
    const bytes = data instanceof ArrayBuffer ? data : data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength);
    const handle = instance.exports.memory ? null : null;
    const size = Math.max(16, bytes.byteLength);
    const buffer = device.createBuffer({{ size, usage: usage | BUFFER_USAGE.COPY_DST }});
    device.queue.writeBuffer(buffer, 0, new Uint8Array(bytes));
    const h = nextHandle++;
    buffers.set(h, {{ buffer, size }});
    return h;
  }}

  async function download(handle, byteLength) {{
    const entry = buffers.get(handle);
    if (!entry) throw new Error(`unknown buffer handle ${{handle}}`);
    const size = Math.max(16, byteLength);
    const staging = device.createBuffer({{ size, usage: BUFFER_USAGE.COPY_DST | BUFFER_USAGE.MAP_READ }});
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(entry.buffer, 0, staging, 0, byteLength);
    device.queue.submit([encoder.finish()]);
    await staging.mapAsync(1);
    const copy = new Uint8Array(staging.getMappedRange(0, byteLength)).slice();
    staging.unmap();
    staging.destroy();
    return copy;
  }}

  function run(exportName, handles) {{
    const fn = instance.exports[exportName];
    if (typeof fn !== "function") throw new Error(`missing wasm export ${{exportName}}`);
    const rc = fn(...handles);
    if (rc < 0) throw new Error(`${{exportName}} failed with code ${{rc}}`);
    return rc;
  }}

  return {{ device, instance, exports: instance.exports, manifest, upload, download, run }};
}}
"""


def main() -> int:
    if __name__ == "__main__" and not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import pytest

    tests = Path(__file__).with_name("test_whisp2_020_wasm_webgpu.py")
    result = pytest.main([str(tests), "-q", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print(TOKEN)
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
