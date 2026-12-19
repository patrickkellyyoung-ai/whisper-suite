"""Fused Q8_0 x F32 matrix-vector product as a WGSL compute shader (ATLAS3-016).

Computes ``y[r] = sum_b d[r,b] * sum_j q[r,b,j] * x[b*32 + j]`` for a Q8_0
weight matrix of ``rows x cols`` (cols a multiple of 32) and a float32 vector.

WGSL has no int8 or float16 storage, so the loader expands the GGUF Q8_0 blocks
once on the host into:

* ``scales``  - f32, one per block, shape ``(rows, cols/32)``
* ``quants``  - i32, one per weight, shape ``(rows, cols)``

The shader runs one workgroup per output row. Its 64 threads stride over the
row's blocks, and each thread accumulates a partial sum that is reduced in
workgroup memory. Both steps are visible in the WGSL source below.

``matvec_gpu`` runs the shader on a real wgpu device and reads back ``y``.
``matvec_reference`` is a numpy oracle; the tests compare the two.
"""

from __future__ import annotations

import numpy as np

QK8_0 = 32
WORKGROUP_SIZE = 64

WGSL_SOURCE = f"""
struct Params {{
    rows: u32,
    cols: u32,
    blocks_per_row: u32,
    _pad: u32,
}};

@group(0) @binding(0) var<storage, read> scales: array<f32>;
@group(0) @binding(1) var<storage, read> quants: array<i32>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;

var<workgroup> partial: array<f32, {WORKGROUP_SIZE}>;

@compute @workgroup_size({WORKGROUP_SIZE})
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {{
    let row = wg.x;
    let tid = lid.x;
    var acc: f32 = 0.0;
    if (row < params.rows) {{
        // Each thread walks blocks tid, tid+64, ... of this row.
        for (var b: u32 = tid; b < params.blocks_per_row; b = b + {WORKGROUP_SIZE}u) {{
            let d = scales[row * params.blocks_per_row + b];
            var block_sum: f32 = 0.0;
            let base_w = row * params.cols + b * {QK8_0}u;
            let base_x = b * {QK8_0}u;
            for (var j: u32 = 0u; j < {QK8_0}u; j = j + 1u) {{
                block_sum = block_sum + f32(quants[base_w + j]) * x[base_x + j];
            }}
            acc = acc + d * block_sum;
        }}
    }}
    partial[tid] = acc;
    workgroupBarrier();
    // Tree reduction across the workgroup.
    var stride: u32 = {WORKGROUP_SIZE // 2}u;
    loop {{
        if (stride == 0u) {{ break; }}
        if (tid < stride) {{
            partial[tid] = partial[tid] + partial[tid + stride];
        }}
        workgroupBarrier();
        stride = stride / 2u;
    }}
    if (tid == 0u && row < params.rows) {{
        y[row] = partial[0];
    }}
}}
"""


class MatVecError(ValueError):
    """Raised for shape or dtype problems in the matvec inputs."""


def expand_q8_0(scales_per_block: np.ndarray, int8_quants: np.ndarray, rows: int, cols: int):
    """Validate and reshape host-side Q8_0 data into the shader's buffers."""
    if cols % QK8_0 != 0:
        raise MatVecError(f"cols={cols} is not a multiple of {QK8_0}")
    blocks_per_row = cols // QK8_0
    scales = np.ascontiguousarray(scales_per_block, dtype=np.float32).reshape(rows, blocks_per_row)
    quants = np.ascontiguousarray(int8_quants, dtype=np.int8).reshape(rows, cols).astype(np.int32)
    return scales, quants, blocks_per_row


def matvec_reference(scales_per_block, int8_quants, x, rows: int, cols: int) -> np.ndarray:
    """Numpy oracle with the same block structure as the shader."""
    scales, quants, bpr = expand_q8_0(scales_per_block, int8_quants, rows, cols)
    xv = np.ascontiguousarray(x, dtype=np.float32).reshape(-1)
    if xv.size != cols:
        raise MatVecError(f"x has {xv.size} elements, expected {cols}")
    q = quants.reshape(rows, bpr, QK8_0).astype(np.float32)
    xb = xv.reshape(bpr, QK8_0)
    block_sums = np.einsum("rbj,bj->rb", q, xb, dtype=np.float32)
    return (scales * block_sums).sum(axis=1, dtype=np.float32)


def matvec_gpu(scales_per_block, int8_quants, x, rows: int, cols: int) -> np.ndarray:
    """Run the shader on a real wgpu device and return ``y`` as float32."""
    import wgpu  # noqa: PLC0415 - optional runtime, required only for the GPU path

    scales, quants, bpr = expand_q8_0(scales_per_block, int8_quants, rows, cols)
    xv = np.ascontiguousarray(x, dtype=np.float32).reshape(-1)
    if xv.size != cols:
        raise MatVecError(f"x has {xv.size} elements, expected {cols}")

    adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
    device = adapter.request_device_sync()

    usage_store = wgpu.BufferUsage.STORAGE
    buf_scales = device.create_buffer_with_data(data=scales.tobytes(), usage=usage_store)
    buf_quants = device.create_buffer_with_data(data=quants.tobytes(), usage=usage_store)
    buf_x = device.create_buffer_with_data(data=xv.tobytes(), usage=usage_store)
    out_bytes = rows * 4
    buf_y = device.create_buffer(size=out_bytes,
                                 usage=usage_store | wgpu.BufferUsage.COPY_SRC)
    params = np.array([rows, cols, bpr, 0], dtype=np.uint32)
    buf_params = device.create_buffer_with_data(
        data=params.tobytes(), usage=wgpu.BufferUsage.UNIFORM)

    module = device.create_shader_module(code=WGSL_SOURCE)
    pipeline = device.create_compute_pipeline(
        layout="auto", compute={"module": module, "entry_point": "main"})
    layout = pipeline.get_bind_group_layout(0)
    bind_group = device.create_bind_group(layout=layout, entries=[
        {"binding": 0, "resource": {"buffer": buf_scales, "offset": 0, "size": buf_scales.size}},
        {"binding": 1, "resource": {"buffer": buf_quants, "offset": 0, "size": buf_quants.size}},
        {"binding": 2, "resource": {"buffer": buf_x, "offset": 0, "size": buf_x.size}},
        {"binding": 3, "resource": {"buffer": buf_y, "offset": 0, "size": buf_y.size}},
        {"binding": 4, "resource": {"buffer": buf_params, "offset": 0, "size": buf_params.size}},
    ])

    encoder = device.create_command_encoder()
    cpass = encoder.begin_compute_pass()
    cpass.set_pipeline(pipeline)
    cpass.set_bind_group(0, bind_group)
    cpass.dispatch_workgroups(rows, 1, 1)
    cpass.end()
    device.queue.submit([encoder.finish()])

    data = device.queue.read_buffer(buf_y)
    return np.frombuffer(bytes(data), dtype=np.float32).copy()


def gpu_available() -> bool:
    try:
        import wgpu  # noqa: PLC0415
        return len(wgpu.gpu.enumerate_adapters_sync()) > 0
    except Exception:  # noqa: BLE001 - any failure means no usable GPU path
        return False
