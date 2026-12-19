"""Tests for WHISP2-020: WASM32 WebGPU target emitter for .wh tensor + shader programs."""
from __future__ import annotations

import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import wasmtime

ROOT = Path(__file__).resolve().parents[2]      # .../whisper_lang
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.v2_ai.wasm_webgpu import (  # noqa: E402
    TOKEN,
    HOST_MODULE,
    USAGE_STORAGE,
    WasmWebGpuError,
    emit_program,
    reflect_wgsl,
)

I32 = wasmtime.ValType.i32()

SHADER_WH = """
fn host_helper():
    return 7

shader wgsl {
    @group(0) @binding(0) var<storage, read> values: array<u32>;
    @group(0) @binding(1) var<storage, read_write> total: u32;

    @compute @workgroup_size(1)
    fn summarize() {
        var sum = 0u;
        for (var i = 0u; i < arrayLength(&values); i++) {
            sum += values[i];
        }
        total = sum;
    }
}
"""

TENSOR_WH = """
fn scale_add(a: tensor<f32, [4, 3]>, b: tensor<f32, [4, 3]>) -> tensor<f32, [4, 3]>:
    let prod = a * b
    return prod + a

fn sub_div(a: tensor<f32, [2, 3]>, b: tensor<f32, [2, 3]>) -> tensor<f32, [2, 3]>:
    return (a - b) / b

fn matmul2d(a: tensor<f32, [2, 3]>, b: tensor<f32, [3, 2]>) -> tensor<f32, [2, 2]>:
    return a @ b

fn int_add(a: tensor<i32, [3, 2]>, b: tensor<i32, [3, 2]>) -> tensor<i32, [3, 2]>:
    return a + b
"""


# --------------------------------------------------------- wasmtime mock host
class MockWhisperGpu:
    """Python implementation of the whisper_gpu host ABI for wasmtime tests."""

    def __init__(self, manifest: dict):
        self.manifest = manifest
        self.buffers: dict[int, np.ndarray] = {}
        self.next_handle = 1
        self.calls: list[tuple] = []
        self.store = None
        self.memory = None
        self.fail_buf_new = False
        self.fail_dispatch = False
        self.mode = "compute"  # "compute" | "record"
        self.op_by_shader: dict[int, dict] = {}
        for fn in manifest.get("functions", []):
            for op in fn["ops"]:
                self.op_by_shader[op["shader_id"]] = {
                    "op": op["op"],
                    "element": fn["result"]["element"],
                    "out_shape": op["output_shape"],
                }

    # -- host helpers --
    def upload(self, array: np.ndarray) -> int:
        data = np.ascontiguousarray(array).tobytes()
        handle = self.next_handle
        self.next_handle += 1
        self.buffers[handle] = np.frombuffer(data, dtype=np.uint8).copy()
        return handle

    def download(self, handle: int, dtype=np.float32) -> np.ndarray:
        raw = self.buffers[handle].tobytes()
        return np.frombuffer(raw, dtype=dtype).copy()

    # -- imports --
    def _buf_new(self, size: int, usage: int) -> int:
        if self.fail_buf_new:
            return -1
        handle = self.next_handle
        self.next_handle += 1
        self.buffers[handle] = np.zeros(max(16, size), dtype=np.uint8)
        return handle

    def _write(self, handle: int, ptr: int, nbytes: int) -> int:
        if handle not in self.buffers:
            return -1
        data = self.memory.read(self.store, ptr, ptr + nbytes)
        self.buffers[handle][:nbytes] = np.frombuffer(data, dtype=np.uint8)
        return 0

    def _read(self, handle: int, ptr: int, nbytes: int) -> int:
        if handle not in self.buffers:
            return -1
        self.memory.write(self.store, self.buffers[handle][:nbytes].tobytes(), ptr)
        return 0

    def _dispatch(self, shader_id: int, gx: int, gy: int, gz: int,
                  bind_ptr: int, count: int) -> int:
        if self.fail_dispatch:
            return 7
        raw = self.memory.read(self.store, bind_ptr, bind_ptr + count * 4)
        handles = struct.unpack(f"<{count}i", raw)
        self.calls.append((shader_id, gx, gy, gz, handles))
        if self.mode == "record":
            return 0
        spec = self.op_by_shader[shader_id]
        op, element = spec["op"], spec["element"]
        dtype = np.float32 if element == "f32" else np.int32
        lhs = np.frombuffer(self.buffers[handles[0]].tobytes(), dtype=dtype)
        rhs = np.frombuffer(self.buffers[handles[1]].tobytes(), dtype=dtype)
        if op == "add":
            out = lhs + rhs
        elif op == "sub":
            out = lhs - rhs
        elif op == "mul":
            out = lhs * rhs
        elif op == "div":
            out = (lhs / rhs).astype(dtype) if element == "f32" else np.trunc(lhs / rhs).astype(dtype)
        elif op == "matmul":
            m, n = spec["out_shape"]
            k = lhs.size // m
            out = (lhs.reshape(m, k) @ rhs.reshape(k, n)).reshape(-1).astype(dtype)
        else:
            return 9
        out_bytes = np.ascontiguousarray(out.astype(dtype)).tobytes()
        self.buffers[handles[2]] = np.frombuffer(out_bytes, dtype=np.uint8).copy()
        return 0

    def instantiate(self, wasm: bytes):
        engine = wasmtime.Engine()
        module = wasmtime.Module(engine, wasm)
        store = wasmtime.Store(engine)
        linker = wasmtime.Linker(engine)
        ft_new = wasmtime.FuncType([I32, I32], [I32])
        ft_rw = wasmtime.FuncType([I32, I32, I32], [I32])
        ft_disp = wasmtime.FuncType([I32] * 6, [I32])
        linker.define(store, HOST_MODULE, "gpu_buf_new",
                      wasmtime.Func(store, ft_new, self._buf_new))
        linker.define(store, HOST_MODULE, "gpu_write",
                      wasmtime.Func(store, ft_rw, self._write))
        linker.define(store, HOST_MODULE, "gpu_read",
                      wasmtime.Func(store, ft_rw, self._read))
        linker.define(store, HOST_MODULE, "gpu_dispatch",
                      wasmtime.Func(store, ft_disp, self._dispatch))
        instance = linker.instantiate(store, module)
        self.store = store
        self.memory = instance.exports(store)["memory"]
        self.instance = instance
        self.exports = instance.exports(store)
        return self.exports


# ------------------------------------------------------------------- tests ---
def test_token_and_reflection_metadata():
    assert TOKEN == "WHISP2-020-R2_OK"
    target = emit_program(SHADER_WH)
    shader = target.manifest["shaders"][0]
    assert shader["entry_point"] == "summarize"
    assert shader["workgroup_size"] == [1, 1, 1]
    assert [b["name"] for b in shader["bindings"]] == ["values", "total"]
    assert shader["bindings"][0]["access"] == "read"
    assert shader["bindings"][1]["access"] == "read_write"
    assert target.manifest["shader_dispatch"][0]["binding_count"] == 2


def test_reflect_wgsl_edge_cases():
    entries = reflect_wgsl("""
        // comment with @group(9) @binding(9) var<storage> fake: array<f32>;
        @binding(1) @group(0) var<storage, read_write> out: array<f32>;
        @group(0) @binding(0) var<storage, read> inp: array<f32>;
        @uniform @group(1) @binding(0) var<uniform> k: vec4f;
        @compute @workgroup_size(8, 4)
        fn step() {}
        @compute @workgroup_size(1, 2, 3) fn second() {}
    """.replace("@uniform ", ""))
    assert [e.name for e in entries] == ["step", "second"]
    assert entries[0].workgroup_size == (8, 4, 1)
    assert entries[1].workgroup_size == (1, 2, 3)
    # sorted by (group, binding) despite reversed attribute order
    assert [(b.group, b.binding, b.name, b.address_space, b.access) for b in entries[0].bindings] == [
        (0, 0, "inp", "storage", "read"),
        (0, 1, "out", "storage", "read_write"),
        (1, 0, "k", "uniform", None),
    ]
    for bad, code in [
        ("", "WGSL_EMPTY"),
        ("fn main() {}", "WGSL_NO_ENTRY_POINT"),
        ("@compute @workgroup_size(0) fn a() {}", "WGSL_WORKGROUP"),
        ("@compute @workgroup_size(X) fn a() {}", "WGSL_WORKGROUP"),
        ("@compute @workgroup_size(1) fn a() {", "WGSL_SYNTAX"),
        ("@group(0) @binding(0) var<storage> a: array<f32>;"
         "@group(0) @binding(0) var<storage> b: array<f32>;"
         "@compute @workgroup_size(1) fn a() {}", "WGSL_DUPLICATE_BINDING"),
        ("@group(0) @binding(0) var<workgroup> a: f32;"
         "@compute @workgroup_size(1) fn a() {}", "WGSL_BINDING"),
        ("@compute @workgroup_size(1) fn a() {}\\n@compute @workgroup_size(1) fn a() {}",
         "WGSL_DUPLICATE_ENTRY"),
    ]:
        with pytest.raises(WasmWebGpuError) as exc:
            reflect_wgsl(bad)
        assert exc.value.code == code or code in str(exc.value), (bad, str(exc.value))


def test_emit_shader_program_wasm_runs_through_mock_host():
    target = emit_program(SHADER_WH)
    assert target.wasm[:8] == b"\x00asm\x01\x00\x00\x00"
    host = MockWhisperGpu(target.manifest)
    host.mode = "record"
    exports = host.instantiate(target.wasm)
    assert "memory" in target.manifest["exports"]
    dispatch_name = target.manifest["shader_dispatch"][0]["export"]
    assert dispatch_name.startswith("dispatch_0_")
    fn = exports[dispatch_name]
    # Put a handle table [11, 22] into linear memory at address 64.
    host.memory.write(host.store, struct.pack("<2i", 11, 22), 64)
    status = fn(host.store, 2, 1, 1, 64, 2)
    assert status == 0
    assert host.calls == [(0, 2, 1, 1, (11, 22))]
    assert host.exports["memory"].data_len(host.store) >= 65536


def test_tensor_program_wasm_end_to_end_numerics():
    target = emit_program(TENSOR_WH)
    assert not list(target.manifest["exports"])[-1].startswith("dispatch")
    assert {f["export"] for f in target.manifest["functions"]} == {
        "run_scale_add", "run_sub_div", "run_matmul2d", "run_int_add"}
    host = MockWhisperGpu(target.manifest)

    def run(name, *arrays):
        handles = [host.upload(a) for a in arrays]
        host.instantiate(target.wasm)
        out_handle = host.exports[name](host.store, *handles)
        assert out_handle > 0
        result_spec = next(f for f in target.manifest["functions"]
                           if f["export"] == name)["result"]
        dtype = np.float32 if result_spec["element"] == "f32" else np.int32
        arr = host.download(out_handle, dtype)
        return arr.reshape(result_spec["shape"]), out_handle

    rng = np.random.default_rng(7)
    a = rng.standard_normal((4, 3)).astype(np.float32)
    b = (rng.standard_normal((4, 3)).astype(np.float32) + 0.5)
    out, _ = run("run_scale_add", a, b)
    assert np.allclose(out, a * b + a, atol=1e-6)

    c = rng.standard_normal((2, 3)).astype(np.float32)
    d = (rng.standard_normal((2, 3)).astype(np.float32) + np.where(a[:2] > 0, 2.0, -2.0))
    d = np.where(np.abs(d) < 0.5, 1.5, d).astype(np.float32)
    out2, _ = run("run_sub_div", c, d)
    assert np.allclose(out2, (c - d) / d, atol=1e-5)

    m1 = rng.standard_normal((2, 3)).astype(np.float32)
    m2 = rng.standard_normal((3, 2)).astype(np.float32)
    out3, _ = run("run_matmul2d", m1, m2)
    assert out3.shape == (2, 2)
    assert np.allclose(out3, m1 @ m2, atol=1e-5)

    i1 = np.array([[1, -5], [7, 0], [3, 9]], dtype=np.int32)
    i2 = np.array([[2, 4], [-3, 1], [6, 2]], dtype=np.int32)
    out4, _ = run("run_int_add", i1, i2)
    assert out4.dtype == np.int32
    assert np.array_equal(out4, i1 + i2)


def test_temp_buffers_and_binding_tables_and_host_failures():
    target = emit_program(TENSOR_WH)
    host = MockWhisperGpu(target.manifest)
    a = np.ones((4, 3), dtype=np.float32)
    b = np.full((4, 3), 2.0, dtype=np.float32)
    ha, hb = host.upload(a), host.upload(b)
    host.instantiate(target.wasm)
    # scale_add has 2 ops (mul + add) -> 4 total buffers: 2 inputs + 2 outputs
    result = host.exports["run_scale_add"](host.store, ha, hb)
    assert result > 0 and len(host.buffers) == 4
    # dispatch sequence: two calls, each with 3 handles in [lhs, rhs, out] order
    assert len(host.calls) == 2
    for shader_id, gx, gy, gz, handles in host.calls:
        assert gx == 1 and gy == 1 and gz == 1
        assert len(handles) == 3 and all(h in host.buffers for h in handles)
        # binding table stored at the manifest-recorded pointer
    op0, op1 = target.manifest["functions"][0]["ops"]
    assert op0["binding_table_ptr"] != op1["binding_table_ptr"]
    raw0 = host.memory.read(host.store, op0["binding_table_ptr"],
                            op0["binding_table_ptr"] + 12)
    assert struct.unpack("<3i", raw0) == host.calls[0][4]
    # host gpu_buf_new failure -> wasm returns -1
    host2 = MockWhisperGpu(target.manifest)
    ha2, hb2 = host2.upload(a), host2.upload(b)
    host2.instantiate(target.wasm)
    host2.fail_buf_new = True
    assert host2.exports["run_scale_add"](host2.store, ha2, hb2) == -1
    # host dispatch failure -> wasm returns -2
    host3 = MockWhisperGpu(target.manifest)
    ha3, hb3 = host3.upload(a), host3.upload(b)
    host3.instantiate(target.wasm)
    host3.fail_dispatch = True
    assert host3.exports["run_scale_add"](host3.store, ha3, hb3) == -2


def test_generated_shaders_validate_and_execute_on_live_webgpu():
    wgpu = pytest.importorskip("wgpu")
    device = wgpu.gpu.request_adapter_sync(power_preference="low-power").request_device_sync()
    target = emit_program(TENSOR_WH)
    by_source = {}
    for shader in target.manifest["shaders"]:
        by_source.setdefault(shader["source"], shader)

    def run_shader(shader, arrays, out_shape, dtype):
        module = device.create_shader_module(code=shader["wgsl"])
        pipeline = device.create_compute_pipeline(
            layout="auto",
            compute={"module": module, "entry_point": shader["entry_point"]})
        in_buffers = [
            device.create_buffer_with_data(data=np.ascontiguousarray(a).tobytes(),
                                           usage=wgpu.BufferUsage.STORAGE)
            for a in arrays
        ]
        out_n = int(np.prod(out_shape))
        out_buffer = device.create_buffer(
            size=4 * out_n,
            usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC)
        bind_group = device.create_bind_group(
            layout=pipeline.get_bind_group_layout(0),
            entries=[{"binding": i, "resource": {"buffer": buf}}
                     for i, buf in enumerate([*in_buffers, out_buffer])])
        encoder = device.create_command_encoder()
        pass_ = encoder.begin_compute_pass()
        pass_.set_pipeline(pipeline)
        pass_.set_bind_group(0, bind_group)
        gx = (out_n + 63) // 64
        pass_.dispatch_workgroups(gx, 1, 1)
        pass_.end()
        device.queue.submit([encoder.finish()])
        raw = device.queue.read_buffer(out_buffer)
        return np.frombuffer(raw, dtype=dtype).reshape(out_shape)

    rng = np.random.default_rng(11)
    a = rng.standard_normal((4, 3)).astype(np.float32)
    b = (rng.standard_normal((4, 3)).astype(np.float32) + 0.5)
    add_out = run_shader(by_source["tensor:add"], [a, b], (4, 3), np.float32)
    assert np.allclose(add_out, a + b, atol=1e-5)
    mul_out = run_shader(by_source["tensor:mul"], [a, b], (4, 3), np.float32)
    assert np.allclose(mul_out, a * b, atol=1e-5)
    u = rng.standard_normal((2, 3)).astype(np.float32)
    v = (rng.standard_normal((3, 2)).astype(np.float32) + 0.25)
    mm_out = run_shader(by_source["tensor:matmul"], [u, v], (2, 2), np.float32)
    assert np.allclose(mm_out, u @ v, atol=1e-4)
    i1 = np.array([[1, -5], [7, 0], [3, 9]], dtype=np.int32)
    i2 = np.array([[2, 4], [-3, 1], [6, 2]], dtype=np.int32)
    add_i = run_shader(by_source["tensor:add"], [i1, i2], (3, 2), np.int32) \
        if by_source["tensor:add"]["bindings"][0]["type"] == "array<i32>" else None
    # tensor:add was deduplicated for f32 first; int_add has its own f32/i32 shader key.
    i32_shaders = [s for s in target.manifest["shaders"]
                   if s["source"] == "tensor:add" and s["bindings"][0]["type"] == "array<i32>"]
    assert i32_shaders, "expected a separate i32 add shader"
    add_i = run_shader(i32_shaders[0], [i1, i2], (3, 2), np.int32)
    assert np.array_equal(add_i, i1 + i2)


def test_write_bundle_manifest_and_js_syntax(tmp_path):
    target = emit_program(TENSOR_WH, module_name="whisper_test")
    out = tmp_path / "bundle"
    written = target.write(out)
    paths = {p.relative_to(out).as_posix() for p in written}
    assert {"module.wasm", "host.js", "manifest.json"} <= paths
    assert all(p.startswith("shaders/") for p in paths - {"module.wasm", "host.js", "manifest.json"})
    assert (out / "module.wasm").read_bytes() == target.wasm
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest == target.manifest
    assert manifest["module_name"] == "whisper_test"
    assert manifest["abi"]["host_module"] == HOST_MODULE
    assert [i["field"] for i in manifest["abi"]["imports"]] == [
        "gpu_buf_new", "gpu_write", "gpu_read", "gpu_dispatch"]
    assert manifest["memory"]["pages"] >= 1
    assert manifest["memory"]["scratch_base"] == 16
    for fn in manifest["functions"]:
        assert fn["export"].startswith("run_")
        assert fn["params"] and fn["result"]["bytes"] > 0
        for op in fn["ops"]:
            assert 0 <= op["shader_id"] < len(manifest["shaders"])
            assert op["binding_table_ptr"] >= 16
    for shader in manifest["shaders"]:
        assert shader["wgsl"].strip()
        assert shader["bindings"]
        assert (out / "shaders" / f"shader_{shader['id']}.wgsl").read_text(encoding="utf-8") == shader["wgsl"]
    # JS syntax check with node when available
    node = shutil.which("node")
    if node:
        js_file = tmp_path / "host_check.mjs"
        js_file.write_text(target.js, encoding="utf-8")
        proc = subprocess.run([node, "--check", str(js_file)], capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr
    assert "gpu_dispatch" in target.js and "createComputePipeline" in target.js
    # emitter is deterministic
    again = emit_program(TENSOR_WH, module_name="whisper_test")
    assert again.wasm == target.wasm
    assert again.manifest == target.manifest
    assert again.js == target.js


def test_real_repo_rmsnorm_matvec_wh_emits_clean_wasm():
    path = Path(__file__).with_name("rmsnorm_matvec.wh")
    target = emit_program(path)
    assert len(target.manifest["shaders"]) == 1
    shader = target.manifest["shaders"][0]
    assert shader["entry_point"] == "rmsnorm_matvec"
    assert shader["workgroup_size"] == [64, 1, 1]
    names = [b["name"] for b in shader["bindings"]]
    assert names == ["input", "gain", "weights", "output", "epsilon"]
    assert shader["bindings"][3]["access"] == "read_write"
    assert shader["bindings"][4]["address_space"] == "uniform"
    assert shader["bindings"][4]["type"] == "f32"
    assert target.manifest["shader_dispatch"][0]["export"] == "dispatch_0_rmsnorm_matvec"
    host = MockWhisperGpu(target.manifest)
    host.mode = "record"
    host.instantiate(target.wasm)
    host.memory.write(host.store, struct.pack("<5i", 1, 2, 3, 4, 5), 32)
    assert host.exports["dispatch_0_rmsnorm_matvec"](host.store, 4, 1, 1, 32, 5) == 0
    assert host.calls == [(0, 4, 1, 1, (1, 2, 3, 4, 5))]


def test_error_paths_and_unsupported_constructs():
    for src, code in [
        ("", "EMPTY_PROGRAM"),
        ("fn plain(x):\n    return x\n", "EMPTY_PROGRAM"),
        ("fn f(a: tensor<f32, [2, 1]>, b: tensor<f32, [2, 3]>) -> tensor<f32, [2, 3]>:\n"
         "    return a + b\n", "BROADCAST_UNSUPPORTED"),
        ("fn f(a: tensor<f32, [2, 2]>, b: tensor<f32, [2, 3]>) -> tensor<f32, [2, 3]>:\n"
         "    return a + b\n", "TENSOR_IR"),
        ("fn f(a: tensor<f32, [?, 2]>, b: tensor<f32, [?, 2]>) -> tensor<f32, [?, 2]>:\n"
         "    return a + b\n", "UNSUPPORTED_SHAPE"),
        ("fn f(a: tensor<f64, [2, 2]>, b: tensor<f64, [2, 2]>) -> tensor<f64, [2, 2]>:\n"
         "    return a + b\n", "UNSUPPORTED_ELEMENT"),
        ("fn f(a: tensor<f32, [2, 3]>, b: tensor<f32, [2, 2]>) -> tensor<f32, [2, 2]>:\n"
         "    return a @ b\n", "TENSOR_IR"),
        ("fn f(a: tensor<f32, [2, 2]>, b: tensor<f32, [2, 2]>) -> tensor<f32, [2, 2]>:\n"
         "    let c = a\n    return -c\n", "TENSOR_IR"),
        ("fn bad-name(a: tensor<f32, [2, 2]>, b: tensor<f32, [2, 2]>) "
         "-> tensor<f32, [2, 2]>:\n    return a + b\n", "PARSE_ERROR"),
    ]:
        with pytest.raises(WasmWebGpuError) as exc:
            emit_program(src)
        assert code in exc.value.code or code in str(exc.value), (src, str(exc.value))
    with pytest.raises(WasmWebGpuError) as exc:
        emit_program(SHADER_WH, module_name="bad name!")
    assert exc.value.code == "BAD_MODULE_NAME"


def main() -> int:
    rc = pytest.main([str(Path(__file__)), "-q", "-p", "no:cacheprovider"])
    if rc == pytest.ExitCode.OK:
        print(TOKEN)
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
