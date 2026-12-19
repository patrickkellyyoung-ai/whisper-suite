"""CUDA Graph capture for fixed-shape native decode steps (ATLAS3-136).

A fixed-shape single-token decode step is a short chain of tiny kernels
(embedding gather -> RMSNorm -> GEMV -> argmax).  Launching those four kernels
from the host on every token costs more than the kernels themselves.  CUDA
Graphs record the launch chain once and replay it with a single
``cuGraphLaunch``; inputs are updated in-place in the persistent device
buffers, so no re-capture is needed between steps.

This module:

* compiles the decode kernels with NVRTC through the project's shared
  ``CudaDriverBridge`` (``atlas/silicon/nvrtc_driver.py``) — no nvcc/PyCUDA;
* captures the four-launch chain on a private CUDA stream using the driver
  API (``cuStreamBeginCapture`` / ``cuStreamEndCapture``);
* instantiates the graph once (``cuGraphInstantiateWithFlags``) and replays
  it (``cuGraphLaunch``) any number of times for autoregressive decode;
* exposes per-run statistics (node count, capture/replay timings).

The host oracle ``decode_reference`` mirrors the kernels in float64 and is
used by the tests for numerical verification.
"""

from __future__ import annotations

import ctypes
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parents[3]   # .../whisper_atlas
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

TOKEN = "ATLAS3-136-R2_OK"

# CUstreamCU_STREAM_CAPTURE_MODE_GLOBAL = 1 (also captures work queued on
# other streams that join this capture; the capture stream itself is created
# with default flags = 1 -> CU_STREAM_NON_BLOCKING).
_CU_STREAM_NON_BLOCKING = 1
_CU_STREAM_CAPTURE_MODE_GLOBAL = 1

BLOCK_THREADS = 256

# ----------------------------------------------------------------- kernels --
# All four kernels operate on persistent, pre-allocated device buffers.  The
# token id buffer is the only input that changes between replays: argmax
# writes the selected token into ``next_ids`` and the host copies it into
# ``token_ids`` for the next step (a graph must not capture host-side copies
# unless a memcpy node is recorded; keeping it explicit keeps shapes fixed).

KERNEL_SRC = r"""
extern "C" __global__ void gather_embed(const int* __restrict__ token_ids,
                                        const float* __restrict__ table,
                                        float* __restrict__ hidden,
                                        int dim) {
    // One block per batch row, threads stride over the embedding row.
    const int b = blockIdx.x;
    const int t = token_ids[b];
    const long long src = (long long)t * dim;
    const long long dst = (long long)b * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        hidden[dst + i] = table[src + i];
    }
}

extern "C" __global__ void decode_rmsnorm(const float* __restrict__ x,
                                          const float* __restrict__ weight,
                                          float* __restrict__ y,
                                          int dim,
                                          float eps) {
    __shared__ float red[256];
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const long long base = (long long)b * dim;

    float acc = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = x[base + i];
        acc += v * v;
    }
    red[tid] = acc;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    const float inv = rsqrtf(red[0] / (float)dim + eps);
    for (int i = tid; i < dim; i += blockDim.x) {
        y[base + i] = x[base + i] * inv * weight[i];
    }
}

extern "C" __global__ void decode_gemv(const float* __restrict__ y,
                                       const float* __restrict__ W,
                                       const float* __restrict__ bias,
                                       float* __restrict__ logits,
                                       int dim,
                                       int vocab) {
    // grid = (vocab, batch): one block computes one logit via a tree reduce.
    __shared__ float red[256];
    const int v = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const long long yb = (long long)b * dim;
    const long long wb = (long long)v * dim;

    float acc = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        acc += W[wb + i] * y[yb + i];
    }
    red[tid] = acc;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        logits[(long long)b * vocab + v] = red[0] + bias[v];
    }
}

extern "C" __global__ void decode_argmax(const float* __restrict__ logits,
                                         int* __restrict__ next_ids,
                                         int vocab) {
    // One block per batch row. Ties resolve to the lowest vocab index.
    __shared__ float val[256];
    __shared__ int idx[256];
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const long long base = (long long)b * vocab;

    float best_v = -3.402823466e+38f;
    int best_i = 0;
    for (int i = tid; i < vocab; i += blockDim.x) {
        float x = logits[base + i];
        if (x > best_v || (x == best_v && i < best_i)) {
            best_v = x;
            best_i = i;
        }
    }
    val[tid] = best_v;
    idx[tid] = best_i;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            float ov = val[tid + s];
            int oi = idx[tid + s];
            if (ov > val[tid] || (ov == val[tid] && oi < idx[tid])) {
                val[tid] = ov;
                idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) next_ids[b] = idx[0];
}
"""


class CudaGraphError(RuntimeError):
    """Raised for invalid shapes, driver failures, or bad capture state."""


# ------------------------------------------------------------------- oracle --
def decode_reference(token_ids: np.ndarray, table: np.ndarray, weight: np.ndarray,
                     W: np.ndarray, bias: np.ndarray, eps: float = 1e-5
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Float64 host oracle for one fixed-shape decode step.

    Returns ``(next_ids, logits, y)`` with the same semantics as the kernel
    chain: gather -> RMSNorm -> GEMV(logits) -> argmax.
    """
    ids = np.asarray(token_ids, dtype=np.int64)
    hidden = np.asarray(table, dtype=np.float64)[ids]                       # (B, D)
    ms = (hidden * hidden).mean(axis=-1, keepdims=True)
    y = hidden / np.sqrt(ms + eps) * np.asarray(weight, dtype=np.float64)   # (B, D)
    logits = y @ np.asarray(W, dtype=np.float64).T + np.asarray(bias, dtype=np.float64)
    next_ids = np.argmax(logits, axis=-1).astype(np.int32)
    return next_ids, logits.astype(np.float32), y.astype(np.float32)


# ------------------------------------------------------------------- stats --
@dataclass
class GraphStats:
    captures: int = 0
    replays: int = 0
    capture_ms: float = 0.0
    last_replay_ms: float = 0.0
    total_replay_ms: float = 0.0
    graph_node_count: int = 0
    replays_times: list[float] = field(default_factory=list)


# ------------------------------------------------------------- driver bridge --
class _GraphApi:
    """Driver-API bindings for CUDA streams and graphs on ``nvcuda.dll``."""

    def __init__(self, cuda: Any) -> None:
        self.cuda = cuda
        vp = ctypes.c_void_p
        ci = ctypes.c_int
        cu = ctypes.c_uint
        c_sz = ctypes.c_size_t

        cuda.cuStreamCreate.argtypes = [ctypes.POINTER(vp), cu]
        cuda.cuStreamCreate.restype = ci
        stream_destroy = getattr(cuda, "cuStreamDestroy_v2", None) or cuda.cuStreamDestroy
        stream_destroy.argtypes = [vp]
        stream_destroy.restype = ci
        self._stream_destroy = stream_destroy
        cuda.cuStreamSynchronize.argtypes = [vp]
        cuda.cuStreamSynchronize.restype = ci

        begin = getattr(cuda, "cuStreamBeginCapture_v2", None) or getattr(cuda, "cuStreamBeginCapture", None)
        if begin is None:
            raise CudaGraphError("CUDA driver lacks cuStreamBeginCapture")
        begin.argtypes = [vp, ci]
        begin.restype = ci
        self._begin_capture = begin

        cuda.cuStreamEndCapture.argtypes = [vp, ctypes.POINTER(vp)]
        cuda.cuStreamEndCapture.restype = ci
        cuda.cuGraphLaunch.argtypes = [vp, vp]
        cuda.cuGraphLaunch.restype = ci

        inst = (getattr(cuda, "cuGraphInstantiateWithFlags", None)
                or getattr(cuda, "cuGraphInstantiate_v2", None))
        if inst is not None:
            inst.argtypes = [ctypes.POINTER(vp), vp, ctypes.c_ulonglong]
            inst.restype = ci
            self._instantiate = inst
        else:
            # Legacy 5-argument cuGraphInstantiate(exec, graph, errNode, log, size)
            cuda.cuGraphInstantiate.argtypes = [
                ctypes.POINTER(vp), vp, ctypes.POINTER(vp), ctypes.c_char_p, c_sz,
            ]
            cuda.cuGraphInstantiate.restype = ci
            self._instantiate = None

        graph_destroy = getattr(cuda, "cuGraphDestroy", None)
        if graph_destroy is not None:
            graph_destroy.argtypes = [vp]
            graph_destroy.restype = ci
        self._graph_destroy = graph_destroy
        exec_destroy = (getattr(cuda, "cuGraphExecDestroy", None)
                        or getattr(cuda, "cuGraphDestroy", None))
        if exec_destroy is not None:
            exec_destroy.argtypes = [vp]
            exec_destroy.restype = ci
        self._exec_destroy = exec_destroy

        get_nodes = getattr(cuda, "cuGraphGetNodes", None)
        if get_nodes is not None:
            get_nodes.argtypes = [vp, ctypes.POINTER(vp), ctypes.POINTER(c_sz)]
            get_nodes.restype = ci
        self._get_nodes = get_nodes

    @staticmethod
    def _check(rc: int, op: str) -> None:
        if rc != 0:
            raise CudaGraphError(f"CUDA driver error in {op}: code={rc}")

    def stream_create(self) -> ctypes.c_void_p:
        st = ctypes.c_void_p()
        self._check(self.cuda.cuStreamCreate(ctypes.byref(st), _CU_STREAM_NON_BLOCKING),
                    "cuStreamCreate")
        return st

    def stream_destroy(self, st: ctypes.c_void_p) -> None:
        if st and st.value:
            self._check(self._stream_destroy(st), "cuStreamDestroy")

    def stream_sync(self, st: ctypes.c_void_p) -> None:
        self._check(self.cuda.cuStreamSynchronize(st), "cuStreamSynchronize")

    def begin_capture(self, st: ctypes.c_void_p) -> None:
        self._check(self._begin_capture(st, _CU_STREAM_CAPTURE_MODE_GLOBAL),
                    "cuStreamBeginCapture")

    def end_capture(self, st: ctypes.c_void_p) -> ctypes.c_void_p:
        graph = ctypes.c_void_p()
        self._check(self.cuda.cuStreamEndCapture(st, ctypes.byref(graph)),
                    "cuStreamEndCapture")
        if not graph.value:
            raise CudaGraphError("cuStreamEndCapture returned a null graph")
        return graph

    def instantiate(self, graph: ctypes.c_void_p) -> ctypes.c_void_p:
        exec_ = ctypes.c_void_p()
        if self._instantiate is not None:
            self._check(self._instantiate(ctypes.byref(exec_), graph, 0),
                        "cuGraphInstantiateWithFlags")
        else:
            err = ctypes.c_void_p()
            self._check(self.cuda.cuGraphInstantiate(
                ctypes.byref(exec_), graph, ctypes.byref(err), None, 0),
                "cuGraphInstantiate")
        if not exec_.value:
            raise CudaGraphError("cuGraphInstantiate returned a null exec handle")
        return exec_

    def launch(self, exec_: ctypes.c_void_p, st: ctypes.c_void_p) -> None:
        self._check(self.cuda.cuGraphLaunch(exec_, st), "cuGraphLaunch")

    def node_count(self, graph: ctypes.c_void_p) -> int:
        if self._get_nodes is None:
            return 0
        n = ctypes.c_size_t(0)
        rc = self._get_nodes(graph, None, ctypes.byref(n))
        if rc != 0:
            return 0
        return int(n.value)

    def destroy(self, graph: ctypes.c_void_p, exec_: ctypes.c_void_p) -> None:
        if exec_ is not None and exec_.value and self._exec_destroy is not None:
            self._exec_destroy(exec_)
        if graph is not None and graph.value and self._graph_destroy is not None:
            self._graph_destroy(graph)


# ------------------------------------------------------------------ weights --
@dataclass(frozen=True)
class DecodeShape:
    """Fixed dimensions of the captured decode step."""
    batch: int
    dim: int
    vocab: int

    def validate(self) -> None:
        for name in ("batch", "dim", "vocab"):
            v = getattr(self, name)
            if not isinstance(v, int) or isinstance(v, bool) or v < 1:
                raise CudaGraphError(f"{name} must be a positive int, got {v!r}")
        if self.dim > 4096:
            raise CudaGraphError(f"dim={self.dim} exceeds kernel shared-memory limit")
        if self.vocab > 1_000_000:
            raise CudaGraphError(f"vocab={self.vocab} is unreasonably large")


def _as_float32_array(name: str, value: Any, shape: tuple[int, ...]) -> np.ndarray:
    arr = value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    if arr.shape != shape:
        raise CudaGraphError(f"{name} must have shape {shape}, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise CudaGraphError(f"{name} contains non-finite values")
    return arr


# ------------------------------------------------------------- decode graph --
class FixedShapeDecodeGraph:
    """Captured fixed-shape decode step (gather -> RMSNorm -> GEMV -> argmax).

    Weights are snapshotted into persistent device buffers once.  Each call to
    :meth:`step` writes token ids into the persistent input buffer, replays
    the captured graph once (a single ``cuGraphLaunch``), and returns the
    argmax token ids along with the logits computed by the graph.

    Graph capture happens on the first :meth:`capture` call (explicit, or
    lazily on the first :meth:`step`).  Subsequent steps reuse the same
    graph/exec pair; the graph and exec handles are released by :meth:`close`
    or the context-manager protocol.
    """

    def __init__(self, table: Any, weight: Any, W: Any, bias: Any,
                 *, batch: int, eps: float = 1e-5, device_idx: int = 0,
                 driver: Any = None) -> None:
        import torch  # noqa: PLC0415

        self._torch = torch
        self.eps = float(eps)
        if not np.isfinite(self.eps) or self.eps < 0.0:
            raise CudaGraphError(f"eps must be finite and non-negative, got {eps!r}")

        table_np = _as_float32_array("table", table, np.asarray(
            table.detach().cpu().numpy() if hasattr(table, "detach") else table).shape)
        vocab_full, dim = table_np.shape
        w_np = _as_float32_array("W", W, (np.asarray(
            W.detach().cpu().numpy() if hasattr(W, "detach") else W).shape[0], dim))
        vocab = w_np.shape[0]
        if vocab != vocab_full:
            raise CudaGraphError(f"table vocab {vocab_full} != W vocab {vocab}")
        weight_np = _as_float32_array("weight", weight, (dim,))
        bias_np = _as_float32_array("bias", bias, (vocab,))
        self.shape = DecodeShape(batch=int(batch), dim=int(dim), vocab=int(vocab))
        self.shape.validate()

        from atlas.silicon.nvrtc_driver import get_driver  # noqa: PLC0415
        self._driver = driver if driver is not None else get_driver()
        self._api = _GraphApi(self._driver.cuda)
        self.device_idx = int(device_idx)

        dev = torch.device(f"cuda:{self.device_idx}")
        self._table = torch.from_numpy(table_np).to(dev).contiguous()
        self._weight = torch.from_numpy(weight_np).to(dev).contiguous()
        self._W = torch.from_numpy(w_np).to(dev).contiguous()
        self._bias = torch.from_numpy(bias_np).to(dev).contiguous()

        s = self.shape
        self._token_ids = torch.zeros(s.batch, dtype=torch.int32, device=dev)
        self._next_ids = torch.zeros(s.batch, dtype=torch.int32, device=dev)
        self._hidden = torch.empty((s.batch, s.dim), dtype=torch.float32, device=dev)
        self._y = torch.empty_like(self._hidden)
        self._logits = torch.empty((s.batch, s.vocab), dtype=torch.float32, device=dev)

        self._gather_fn = self._driver.get_function(KERNEL_SRC, "gather_embed",
                                                    device_idx=self.device_idx)
        self._norm_fn = self._driver.get_function(KERNEL_SRC, "decode_rmsnorm",
                                                  device_idx=self.device_idx)
        self._gemv_fn = self._driver.get_function(KERNEL_SRC, "decode_gemv",
                                                  device_idx=self.device_idx)
        self._argmax_fn = self._driver.get_function(KERNEL_SRC, "decode_argmax",
                                                    device_idx=self.device_idx)

        self._stream: ctypes.c_void_p | None = None
        self._graph: ctypes.c_void_p | None = None
        self._exec: ctypes.c_void_p | None = None
        self._captured = False
        self._closed = False
        self.stats = GraphStats()

    # -- validation ---------------------------------------------------------
    def _require_open(self) -> None:
        if self._closed:
            raise CudaGraphError("decode graph has been closed")

    def _coerce_token_ids(self, token_ids: Any) -> "Any":
        torch = self._torch
        if isinstance(token_ids, torch.Tensor):
            t = token_ids.detach()
        else:
            t = torch.as_tensor(token_ids)
        if t.dtype not in (torch.int32, torch.int64):
            raise CudaGraphError(f"token_ids must be int32/int64, got {t.dtype}")
        if t.ndim != 1 or t.shape[0] != self.shape.batch:
            raise CudaGraphError(
                f"token_ids must have shape ({self.shape.batch},), got {tuple(t.shape)}")
        if t.numel() and int(t.min().item()) < 0:
            raise CudaGraphError("token_ids must be non-negative")
        if t.numel() and int(t.max().item()) >= self.shape.vocab:
            raise CudaGraphError(
                f"token_ids out of range for vocab={self.shape.vocab}")
        return t.to(device=f"cuda:{self.device_idx}", dtype=torch.int32).contiguous()

    # -- capture / replay ---------------------------------------------------
    def _launch_chain(self, stream_ptr: int) -> None:
        s = self.shape
        d = self._driver
        grid_vocab = (s.vocab, s.batch, 1)
        d.launch(self._gather_fn, (s.batch, 1, 1), (BLOCK_THREADS, 1, 1),
                 [self._token_ids, self._table, self._hidden, int(s.dim)],
                 stream_ptr=stream_ptr)
        d.launch(self._norm_fn, (s.batch, 1, 1), (BLOCK_THREADS, 1, 1),
                 [self._hidden, self._weight, self._y, int(s.dim), float(self.eps)],
                 stream_ptr=stream_ptr)
        d.launch(self._gemv_fn, grid_vocab, (BLOCK_THREADS, 1, 1),
                 [self._y, self._W, self._bias, self._logits,
                  int(s.dim), int(s.vocab)],
                 stream_ptr=stream_ptr)
        d.launch(self._argmax_fn, (s.batch, 1, 1), (BLOCK_THREADS, 1, 1),
                 [self._logits, self._next_ids, int(s.vocab)],
                 stream_ptr=stream_ptr)

    def capture(self) -> "FixedShapeDecodeGraph":
        """Record and instantiate the graph. Idempotent while open."""
        self._require_open()
        if self._captured:
            return self
        t0 = time.perf_counter()
        stream = self._api.stream_create()
        self._stream = stream
        try:
            self._api.begin_capture(stream)
            self._launch_chain(stream.value)
            graph = self._api.end_capture(stream)
            self._graph = graph
            exec_ = self._api.instantiate(graph)
            self._exec = exec_
        except Exception:
            # A failed capture leaves the stream unusable for capture; make
            # sure nothing half-built leaks and the stream is destroyed.
            if self._graph is not None or self._exec is not None:
                self._api.destroy(self._graph, self._exec)
                self._graph = self._exec = None
            self._api.stream_destroy(stream)
            self._stream = None
            raise
        self._captured = True
        self.stats.captures = 1
        self.stats.capture_ms = (time.perf_counter() - t0) * 1000.0
        self.stats.graph_node_count = self._api.node_count(self._graph)
        return self

    def replay(self, n: int = 1) -> None:
        """Replay the captured graph ``n`` times on the capture stream."""
        self._require_open()
        if not isinstance(n, int) or isinstance(n, bool) or n < 1:
            raise CudaGraphError(f"n must be a positive int, got {n!r}")
        if not self._captured:
            self.capture()
        t0 = time.perf_counter()
        for _ in range(n):
            self._api.launch(self._exec, self._stream)
            self._api.stream_sync(self._stream)
        elapsed = (time.perf_counter() - t0) * 1000.0
        self.stats.replays += n
        self.stats.last_replay_ms = elapsed / n
        self.stats.total_replay_ms += elapsed
        self.stats.replays_times.append(elapsed / n)

    def step(self, token_ids: Any) -> tuple["Any", "Any"]:
        """Set input tokens, replay once, return ``(next_ids, logits)`` on CPU.

        Inputs are written into the persistent token buffer (a device-to-device
        copy outside the graph), the graph is replayed once, and the resulting
        argmax ids and logits are copied back to host for inspection.
        """
        self._require_open()
        ids = self._coerce_token_ids(token_ids)
        self._token_ids.copy_(ids)
        self._torch.cuda.synchronize(self.device_idx)
        self.replay(1)
        next_ids = self._next_ids.to("cpu", non_blocking=False).clone()
        logits = self._logits.to("cpu", non_blocking=False).clone()
        return next_ids, logits

    def decode(self, prompt_token: int, steps: int) -> list[int]:
        """Autoregressively decode ``steps`` tokens from a single seed token."""
        if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
            raise CudaGraphError(f"steps must be a positive int, got {steps!r}")
        if self.shape.batch != 1:
            raise CudaGraphError("decode helper requires batch=1")
        current = self._coerce_token_ids([int(prompt_token)])
        out: list[int] = []
        for _ in range(steps):
            next_ids, _ = self.step(current)
            tok = int(next_ids[0].item())
            out.append(tok)
            current = self._torch.tensor([tok], dtype=self._torch.int32,
                                         device=f"cuda:{self.device_idx}")
        return out

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._stream is not None:
                self._api.stream_sync(self._stream)
            self._api.destroy(self._graph, self._exec)
        finally:
            if self._stream is not None:
                self._api.stream_destroy(self._stream)
            self._graph = self._exec = self._stream = None

    def __enter__(self) -> "FixedShapeDecodeGraph":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def cuda_available() -> bool:
    try:
        import torch  # noqa: PLC0415
        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return False


def main() -> int:
    import torch  # noqa: PLC0415

    if not cuda_available():
        print("CUDA unavailable")
        return 1
    torch.manual_seed(0)
    vocab, dim = 48, 32
    table = torch.randn(vocab, dim)
    weight = torch.randn(dim)
    W = torch.randn(vocab, dim) * 0.1
    bias = torch.randn(vocab) * 0.1
    with FixedShapeDecodeGraph(table, weight, W, bias, batch=1) as g:
        g.capture()
        next_ids, logits = g.step([3])
        ref_ids, ref_logits, _ = decode_reference(
            np.array([3], np.int32), table.numpy(), weight.numpy(), W.numpy(), bias.numpy())
        ok = int(next_ids[0]) == int(ref_ids[0]) and bool(
            np.allclose(logits.numpy(), ref_logits, atol=1e-3))
        print(f"nodes={g.stats.graph_node_count} captures={g.stats.captures} "
              f"replays={g.stats.replays} token={int(next_ids[0])} ok={ok}")
        print(TOKEN if ok else "FAILED")
        return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
