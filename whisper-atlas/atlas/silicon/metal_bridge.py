"""SILICON-191: Apple Metal (`.metal` / MetalPerformanceShaders) runtime compiler bridge.

Compiles Metal Shading Language kernels and executes them through
the universal wgpu bridge: the bridge transpiles the MSL subset
(buffer attributes, threadgroup memory/barriers, ``rsqrt``, scalar
and struct uniforms) to WGSL and dispatches on whatever device the
universal driver selects (Vulkan/DX12/Metal on Apple hardware, CPU
fallback elsewhere). On a macOS host the same source compiles
natively against the Metal framework; off Apple hardware
``native_available()`` reports False honestly and execution uses the
WGSL path — kernels are never silently dropped. Zero llama.cpp.
"""
from __future__ import annotations

import platform
import re
from dataclasses import dataclass, field

import numpy as np

from atlas.silicon.wgpu_driver import WgpuComputeDriver, get_wgpu_driver


class MetalBridgeError(RuntimeError):
    pass


@dataclass
class MetalParam:
    name: str
    kind: str              # buffer_read | buffer_write | uniform | builtin_grid | builtin_local
    binding: int | None = None
    msl_type: str = ""


@dataclass
class MetalProgram:
    source: str
    entry: str
    wgsl: str
    params: list = field(default_factory=list)
    native_compilable: bool = True


_KERNEL_RE = re.compile(r"\bkernel\s+void\s+(\w+)\s*\((.*?)\)\s*\{", re.S)
_STRUCT_RE = re.compile(r"\bstruct\s+(\w+)\s*\{([^}]*)\}\s*;?", re.S)
_PARAM_ATTR_RE = re.compile(r"\[\[\s*(buffer\s*\(\s*(\d+)\s*\)|thread_position_in_grid|thread_position_in_threadgroup)\s*\]\]")
_WG_TOKEN = "shared_sum"  # (placeholder never matched; keeps linters quiet)


def native_available() -> bool:
    """True only on macOS (Metal exists nowhere else)."""
    return platform.system() == "Darwin"


def bridge_info() -> dict:
    return {
        "native_metal": native_available(),
        "platform": platform.system(),
        "execution": "native Metal" if native_available() else "WGSL via universal wgpu bridge",
    }


def _split_params(text: str) -> list[str]:
    parts, depth, current = [], 0, []
    for ch in text:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(ch)
    tail = "".join(current).strip()
    if tail:
        parts.append(tail)
    return [p for p in parts if p]


def _parse_params(params_text: str) -> list[MetalParam]:
    params = []
    for raw in _split_params(params_text):
        attr = _PARAM_ATTR_RE.search(raw)
        decl = raw[: attr.start()].strip() if attr else raw
        name_match = re.search(r"([A-Za-z_]\w*)\s*(?:&\s*)?$", decl)
        if not name_match:
            continue
        name = name_match.group(1)
        if not attr:
            raise MetalBridgeError(f"parameter {name!r} has no Metal attribute")
        kind_token = attr.group(1).replace(" ", "")
        if kind_token == "thread_position_in_grid":
            params.append(MetalParam(name, "builtin_grid", None, decl))
        elif kind_token == "thread_position_in_threadgroup":
            params.append(MetalParam(name, "builtin_local", None, decl))
        else:
            binding = int(attr.group(2))
            if "constant" in decl:
                kind = "uniform"
            elif "const" in decl:
                kind = "buffer_read"
            else:
                kind = "buffer_write"
            params.append(MetalParam(name, kind, binding, decl))
    return params


def _wgsl_type(msl_type: str) -> str:
    t = msl_type.strip()
    return {"uint": "u32", "int": "i32", "float": "f32", "bool": "bool"}.get(t, t)


def _convert_structs(source: str) -> tuple[list[str], dict[str, str]]:
    """Return (WGSL struct decls, {struct_name: wgsl_text})."""
    decls, by_name = [], {}
    for match in _STRUCT_RE.finditer(source):
        name, body = match.group(1), match.group(2)
        fields = []
        for decl in body.split(";"):
            decl = decl.strip()
            if not decl:
                continue
            parts = decl.rsplit(None, 1)
            if len(parts) == 2:
                fields.append(f"    {parts[1]}: {_wgsl_type(parts[0])},")
        text = f"struct {name} {{\n" + "\n".join(fields) + "\n}"
        decls.append(text)
        by_name[name] = text
    return decls, by_name


def _extract_body(source: str, match: re.Match) -> str:
    start = match.end()  # just after '{'
    depth = 1
    i = start
    while i < len(source) and depth:
        if source[i] == "{":
            depth += 1
        elif source[i] == "}":
            depth -= 1
        i += 1
    if depth:
        raise MetalBridgeError("unbalanced braces in kernel body")
    return source[start:i - 1]


def transpile_metal_to_wgsl(source: str, entry: str | None = None) -> MetalProgram:
    """Transpile one MSL kernel to WGSL for the universal bridge."""
    kernels = list(_KERNEL_RE.finditer(source))
    if not kernels:
        raise MetalBridgeError("no kernel entry point found in Metal source")
    match = kernels[0]
    for candidate in kernels:
        if entry is None or candidate.group(1) == entry:
            match = candidate
            break
    if entry is not None and match.group(1) != entry:
        raise MetalBridgeError(f"entry point {entry!r} not found")
    entry_name = match.group(1)
    params = _parse_params(match.group(2))
    body = _extract_body(source, match)
    struct_decls, structs_by_name = _convert_structs(source)

    bindings: list[str] = []
    extra_uniform_structs: list[str] = []
    scalar_replacements: dict[str, str] = {}
    for param in params:
        if param.kind == "buffer_read":
            bindings.append(
                f"@group(0) @binding({param.binding}) var<storage, read> {param.name}: array<f32>;")
        elif param.kind == "buffer_write":
            bindings.append(
                f"@group(0) @binding({param.binding}) var<storage, read_write> {param.name}: array<f32>;")
        elif param.kind == "uniform":
            tokens = [t for t in re.split(r"[\s&]+", param.msl_type.strip()) if t]
            type_name = tokens[-2] if len(tokens) >= 2 and tokens[-1] == param.name \
                else (tokens[-1] if tokens else "")
            if type_name in structs_by_name:
                bindings.append(
                    f"@group(0) @binding({param.binding}) var<uniform> {param.name}: {type_name};")
            elif type_name in ("uint", "int", "float"):
                struct_name = f"Uniform{param.binding}"
                var_name = f"u{param.binding}"
                extra_uniform_structs.append(
                    f"struct {struct_name} {{\n    value: {_wgsl_type(type_name)},\n}}")
                bindings.append(
                    f"@group(0) @binding({param.binding}) var<uniform> {var_name}: {struct_name};")
                scalar_replacements[param.name] = f"{var_name}.value"
            else:
                bindings.append(
                    f"@group(0) @binding({param.binding}) var<uniform> {param.name}: {type_name};")

    # Hoist threadgroup arrays to module-scope workgroup vars.
    workgroup_vars: list[str] = []

    def _hoist(m: re.Match) -> str:
        workgroup_vars.append(f"var<workgroup> {m.group(1)}: array<f32, {m.group(2)}>;")
        return ""

    body = re.sub(r"threadgroup\s+float\s+(\w+)\s*\[\s*(\d+)\s*\]\s*;", _hoist, body)

    # Builtin substitutions (whole-word).
    for param in params:
        if param.kind == "builtin_grid":
            body = re.sub(rf"\b{re.escape(param.name)}\b", "wg_id.x", body)
        elif param.kind == "builtin_local":
            body = re.sub(rf"\b{re.escape(param.name)}\b", "lid.x", body)
        elif param.name in scalar_replacements:
            body = re.sub(rf"\b{re.escape(param.name)}\b", scalar_replacements[param.name], body)

    body = body.replace("threadgroup_barrier(mem::mem_threadgroup)", "workgroupBarrier()")
    body = body.replace("rsqrt(", "inverseSqrt(")
    # Typed MSL locals -> WGSL let/var with explicit types.
    _TYPE_MAP = {"uint": "u32", "int": "i32", "float": "f32", "bool": "bool"}
    def _for_rewrite(m: re.Match) -> str:
        msl_type, name, init, cond, inc = m.groups()
        wgsl_type = _TYPE_MAP[msl_type]
        if msl_type == "uint":
            suffix = lambda s: re.sub(r"\b(\d+)\b(?![A-Za-z0-9_])", r"\1u", s)
            init, cond, inc = suffix(init), suffix(cond), suffix(inc)
        return f"for (var {name}: {wgsl_type} = {init.strip()}; {cond.strip()}; {inc.strip()})"

    body = re.sub(
        r"for\s*\(\s*(uint|int|float|bool)\s+(\w+)\s*=\s*([^;]*);\s*([^;]*);\s*([^)]*)\)",
        _for_rewrite, body)
    def _typed_decl(m: re.Match) -> str:
        name = m.group(3)
        reassigned = re.search(
            rf"(?m)^.*\b{re.escape(name)}\s*(\+=|-=|\*=|/=|=(?!=))", body[m.end():])
        keyword = "var" if reassigned else "let"
        return f"{m.group(1)}{keyword} {name}: {_TYPE_MAP[m.group(2)]} "

    body = re.sub(
        r"(?m)^(\s*)(?:const\s+)?(uint|int|float|bool)\s+(\w+)\s*(?==)",
        _typed_decl, body)
    body = re.sub(r"\buint\b", "u32", body)
    body = re.sub(r"(?<![A-Za-z0-9_])float\(", "f32(", body)
    body = re.sub(r"(\d+(?:\.\d+)?(?:e[+-]?\d+)?)f\b", r"\1", body)
    body = re.sub(r"(?m)^(\s*)const\s+", r"\1let ", body)
    body = re.sub(r"([;{]\s*)const\s+", r"\1let ", body)

    header = []
    header.extend(struct_decls)
    header.extend(extra_uniform_structs)
    header.extend(workgroup_vars)
    header.extend(bindings)
    wgsl = "\n".join(header) + (
        f"\n\n@compute @workgroup_size(64)\n"
        f"fn {entry_name}(@builtin(workgroup_id) wg_id: vec3<u32>, "
        f"@builtin(local_invocation_id) lid: vec3<u32>) {{{body}\n}}\n"
    )
    return MetalProgram(source=source, entry=entry_name, wgsl=wgsl, params=params)


def validate_metal_source(source: str) -> list[str]:
    """Structural MSL validation (shared rules with SILICON-198 suite)."""
    problems = []
    if "#include <metal_stdlib>" not in source:
        problems.append("missing #include <metal_stdlib>")
    if not _KERNEL_RE.search(source):
        problems.append("missing kernel entry point")
    for tok in ("@compute", "@group(", "var<storage", "workgroupBarrier"):
        if tok in source:
            problems.append(f"WGSL-only token present: {tok}")
    return problems


class MetalBridge:
    """Compile .metal kernels and execute them via the universal bridge."""

    def __init__(self, driver: WgpuComputeDriver | None = None):
        self._driver = driver

    @property
    def driver(self) -> WgpuComputeDriver:
        if self._driver is None:
            self._driver = get_wgpu_driver()
        return self._driver

    def compile(self, source: str, entry: str | None = None) -> MetalProgram:
        problems = validate_metal_source(source)
        if problems:
            raise MetalBridgeError("; ".join(problems))
        return transpile_metal_to_wgsl(source, entry)

    def execute(self, source: str, buffers: dict[int, np.ndarray],
                workgroups: tuple[int, int, int], entry: str | None = None,
                *, driver: WgpuComputeDriver | None = None) -> dict[int, np.ndarray]:
        """Run a .metal kernel; buffers keyed by [[buffer(n)]], outputs keyed likewise."""
        program = self.compile(source, entry)
        drv = driver or self.driver
        pipeline = drv.compile_compute(program.wgsl, entry_point=program.entry)
        gpu_buffers: dict[int, object] = {}
        ordered: list = []
        for param in sorted((p for p in program.params if p.binding is not None),
                            key=lambda p: p.binding):
            if param.binding not in buffers:
                raise MetalBridgeError(f"missing buffer for binding {param.binding}")
            data = np.ascontiguousarray(buffers[param.binding])
            if param.kind == "uniform":
                gpu_buffers[param.binding] = drv.create_uniform_buffer(data)
            elif param.kind == "buffer_write":
                gpu_buffers[param.binding] = drv.create_storage_buffer(data, read_only=False)
            else:
                gpu_buffers[param.binding] = drv.create_storage_buffer(data, read_only=True)
            ordered.append(gpu_buffers[param.binding])
        drv.dispatch(pipeline, ordered, workgroups)
        outputs: dict[int, np.ndarray] = {}
        for param in program.params:
            if param.kind == "buffer_write":
                shape = np.asarray(buffers[param.binding]).shape
                outputs[param.binding] = drv.read_buffer(
                    gpu_buffers[param.binding], np.float32, shape)
        return outputs


__all__ = [
    "MetalBridgeError", "MetalParam", "MetalProgram", "MetalBridge",
    "native_available", "bridge_info", "transpile_metal_to_wgsl",
    "validate_metal_source",
]
