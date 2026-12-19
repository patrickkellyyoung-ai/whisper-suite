"""WGSL command-encoder batcher: submit a full layer in one queue submit (ATLAS3-071-R2).

A transformer layer consists of several compute passes (QKV GEMM, RoPE, attention,
output projection, RMSNorm, SwiGLU gate/up, down projection) plus occasional
buffer copies.  Submitting each one separately wastes command-processor time.
``CommandBatch`` accumulates all operations on a single ``GPUCommandEncoder``
and finishes with exactly ONE ``device.queue.submit`` call.

Usage::

    batch = CommandBatch(device)
    batch.dispatch(pipeline_qkv, bg_qkv, (tiles, 1, 1))
    batch.dispatch(pipeline_rope, bg_rope, (heads, tokens, 1))
    batch.dispatch_batch([(pipe_a, bg_a, (1, 1, 1)), (pipe_b, bg_b, (2, 1, 1))])
    batch.copy_buffer(tmp, 0, out, 0, nbytes)
    batch.flush()          # one encoder.finish(), one queue.submit(), stats.submits == 1

Each independent ``dispatch_batch`` call shares one compute pass; plain
``dispatch`` creates its own pass so storage-buffer dependencies between
consecutive calls are ordered.  ``flush`` is a no-op returning ``False`` when
nothing is pending.  Validation happens at enqueue time; an invalid operation
raises ``BatchError`` and never touches the encoder.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

TOKEN = "ATLAS3-071-R2_OK"


class BatchError(ValueError):
    """Raised for invalid dispatch/copy arguments or a closed batch."""


@dataclass(frozen=True)
class BatchStats:
    dispatches: int
    passes: int
    copies: int
    submits: int
    bytes_copied: int


def _check_workgroups(workgroups: Sequence[int]) -> Tuple[int, int, int]:
    if not isinstance(workgroups, (tuple, list)) or len(workgroups) not in (1, 2, 3):
        raise BatchError("workgroups must be a 1-3 item sequence of positive integers")
    vals = list(workgroups) + [1] * (3 - len(workgroups))
    for v in vals:
        if not isinstance(v, int) or isinstance(v, bool) or v < 1 or v > 65535:
            raise BatchError(f"workgroup count must be in 1..65535, got {v!r}")
    return vals[0], vals[1], vals[2]


def _buffer_size(buffer: Any) -> Optional[int]:
    size = getattr(buffer, "size", None)
    return size if isinstance(size, int) else None


class CommandBatch:
    """Accumulates wgpu compute/copy commands for a single queue submit."""

    def __init__(self, device: Any, *, label: str = "cmd-batch") -> None:
        if device is None:
            raise BatchError("device is required")
        self._device = device
        self._label = label
        self._encoder: Any = None
        self._pending: int = 0
        self._dispatches = 0
        self._passes = 0
        self._copies = 0
        self._submits = 0
        self._bytes_copied = 0
        self._closed = False

    # -- introspection --------------------------------------------------------
    @property
    def stats(self) -> BatchStats:
        return BatchStats(self._dispatches, self._passes, self._copies,
                          self._submits, self._bytes_copied)

    @property
    def pending(self) -> int:
        return self._pending

    @property
    def has_pending(self) -> bool:
        return self._pending > 0

    @property
    def closed(self) -> bool:
        return self._closed

    def _open(self) -> None:
        if self._closed:
            raise BatchError("command batch is closed")

    def _ensure_encoder(self) -> Any:
        if self._encoder is None:
            self._encoder = self._device.create_command_encoder(label=self._label)
        return self._encoder

    # -- enqueue operations ---------------------------------------------------
    def dispatch(self, pipeline: Any, bind_group: Any,
                 workgroups: Sequence[int] = (1, 1, 1), *,
                 label: Optional[str] = None) -> None:
        """Append one compute pass containing a single dispatch."""
        self._open()
        if pipeline is None or bind_group is None:
            raise BatchError("dispatch requires a pipeline and bind group")
        x, y, z = _check_workgroups(workgroups)
        encoder = self._ensure_encoder()
        cpass = encoder.begin_compute_pass(label=label or self._label)
        cpass.set_pipeline(pipeline)
        cpass.set_bind_group(0, bind_group)
        cpass.dispatch_workgroups(x, y, z)
        cpass.end()
        self._passes += 1
        self._dispatches += 1
        self._pending += 1

    def dispatch_batch(self, calls: Sequence[Tuple[Any, Any, Sequence[int]]], *,
                       label: Optional[str] = None) -> None:
        """Append one compute pass containing several independent dispatches."""
        self._open()
        items = list(calls)
        if not items:
            raise BatchError("dispatch_batch requires at least one dispatch")
        validated = []
        for item in items:
            if not isinstance(item, (tuple, list)) or len(item) != 3:
                raise BatchError("each dispatch entry must be (pipeline, bind_group, workgroups)")
            pipeline, bind_group, workgroups = item
            if pipeline is None or bind_group is None:
                raise BatchError("dispatch requires a pipeline and bind group")
            validated.append((pipeline, bind_group, _check_workgroups(workgroups)))
        encoder = self._ensure_encoder()
        cpass = encoder.begin_compute_pass(label=label or self._label)
        for pipeline, bind_group, (x, y, z) in validated:
            cpass.set_pipeline(pipeline)
            cpass.set_bind_group(0, bind_group)
            cpass.dispatch_workgroups(x, y, z)
        cpass.end()
        self._passes += 1
        self._dispatches += len(validated)
        self._pending += 1

    def copy_buffer(self, source: Any, source_offset: int, destination: Any,
                    destination_offset: int, size: int) -> None:
        """Append a buffer-to-buffer copy inside the same submit."""
        self._open()
        if source is None or destination is None:
            raise BatchError("copy_buffer requires source and destination buffers")
        for name, value in (("source_offset", source_offset),
                            ("destination_offset", destination_offset), ("size", size)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise BatchError(f"{name} must be a non-negative integer")
        if size == 0:
            raise BatchError("copy size must be positive")
        if source_offset % 4 or destination_offset % 4 or size % 4:
            raise BatchError("copy offsets and size must be 4-byte aligned")
        src_size = _buffer_size(source)
        dst_size = _buffer_size(destination)
        if src_size is not None and source_offset + size > src_size:
            raise BatchError(f"copy source range exceeds buffer size ({src_size})")
        if dst_size is not None and destination_offset + size > dst_size:
            raise BatchError(f"copy destination range exceeds buffer size ({dst_size})")
        encoder = self._ensure_encoder()
        encoder.copy_buffer_to_buffer(source, source_offset, destination,
                                      destination_offset, size)
        self._copies += 1
        self._bytes_copied += size
        self._pending += 1

    # -- submission -----------------------------------------------------------
    def flush(self) -> bool:
        """Finish the encoder and submit all pending commands exactly once."""
        self._open()
        if self._pending == 0:
            return False
        encoder = self._ensure_encoder()
        self._encoder = None
        command_buffer = encoder.finish()
        self._device.queue.submit([command_buffer])
        self._submits += 1
        self._pending = 0
        return True

    commit = flush

    def cancel(self) -> None:
        """Drop pending commands without submitting them."""
        self._open()
        self._encoder = None
        self._pending = 0

    def close(self) -> None:
        if self._closed:
            return
        self._encoder = None
        self._pending = 0
        self._closed = True

    def __enter__(self) -> "CommandBatch":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None and not self._closed:
            self.flush()
        self.close()


def main() -> int:
    plan = [(1, 1, 1), (1, 1, 1), (1, 1, 1)]
    assert all(_check_workgroups(w) == w for w in plan)
    assert _check_workgroups((4,)) == (4, 1, 1)
    print(TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
