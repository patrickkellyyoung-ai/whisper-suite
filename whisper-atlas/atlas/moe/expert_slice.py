"""Zero-copy slicing of packed 3D GGUF expert tensors (ATLAS-363).

MoE GGUF files store all experts of a layer in ONE tensor per projection
(``blk.N.ffn_gate_exps.weight`` / ``ffn_up_exps`` / ``ffn_down_exps``) laid out
``[n_experts, out_features, in_features]`` in memory. GGUF records its
dimensions innermost-first, so the on-disk ``ne`` is ``(in, out, n_experts)``.
Expert ``i`` therefore owns the contiguous byte range

    start = i * expert_nbytes        expert_nbytes = out * row_size(in)
    end   = start + expert_nbytes

where ``row_size`` honours the GGML block geometry (a quantised row is a whole
number of blocks). :class:`ExpertSlicer` turns that arithmetic into
``memoryview`` slices of the original buffer - **no byte is ever copied**, so
slicing expert 0..255 of a multi-gigabyte mmap costs a few hundred bytes of
Python objects, and the views alias the file's pages directly.

Validation is strict and happens once, at construction: unknown dtype, an
``in_features`` that is not a whole number of blocks, a buffer whose length is
not exactly ``n_experts * expert_nbytes``, bool/negative/zero dimensions.
Out-of-range or non-integer expert ids raise instead of wrapping around.

Pass token for the CLI self-check: ``ATLAS-363 PASS``.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any, Iterator, Mapping, Optional, Sequence, Union

from atlas.quant.ggml_types import GgmlType, GgmlTypeError, get_type

__all__ = [
    "ExpertSliceError",
    "ExpertSlice",
    "ExpertSlicer",
    "EXPERT_KINDS",
    "expert_tensor_names",
    "from_source",
    "slice_layer",
    "layers_with_experts",
    "main",
]

PASS_TOKEN = "ATLAS-363 PASS"
EXPERT_KINDS = ("gate", "up", "down")
_KIND_TO_GGUF = {"gate": "ffn_gate_exps", "up": "ffn_up_exps", "down": "ffn_down_exps"}


class ExpertSliceError(ValueError):
    """The expert tensor cannot be sliced as described."""

    code = "INVALID_EXPERT_TENSOR"
    subsystem = "MOE"

    def __init__(self, message: str, *, field: str = "tensor"):
        self.field = field
        super().__init__(message)


def _pos_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ExpertSliceError(f"{name} must be a positive integer, got {value!r}", field=name)
    return value


@dataclass(frozen=True)
class ExpertSlice:
    """One expert's weights: a zero-copy view plus where it lives."""

    expert: int
    shape: tuple          # (out_features, in_features)
    ggml_type: GgmlType
    start: int            # byte offset inside the tensor
    nbytes: int
    file_offset: Optional[int]  # absolute offset in the source file (None for a bare buffer)
    view: memoryview

    @property
    def end(self) -> int:
        return self.start + self.nbytes


class ExpertSlicer:
    """Index the experts of one packed ``[n_experts, out, in]`` tensor without copying.

    ``buffer`` must be exactly the tensor's bytes (e.g. ``source.read_tensor_view(name)``
    or a slice of an mmap). ``base_offset`` is the tensor's absolute file offset, used
    only to report ``file_offset``.
    """

    def __init__(self, buffer: Any, *, n_experts: int, out_features: int, in_features: int,
                 ggml_type: Union[int, str, GgmlType], base_offset: Optional[int] = None):
        self.n_experts = _pos_int("n_experts", n_experts)
        self.out_features = _pos_int("out_features", out_features)
        self.in_features = _pos_int("in_features", in_features)
        try:
            self.ggml_type = ggml_type if isinstance(ggml_type, GgmlType) else get_type(ggml_type)
            self.row_nbytes = self.ggml_type.row_size(self.in_features)
        except GgmlTypeError as exc:
            raise ExpertSliceError(str(exc), field="ggml_type") from exc
        if base_offset is not None and (isinstance(base_offset, bool) or not isinstance(base_offset, int)
                                        or base_offset < 0):
            raise ExpertSliceError(f"base_offset must be a non-negative integer, got {base_offset!r}",
                                   field="base_offset")
        self.base_offset = base_offset
        self.expert_nbytes = self.out_features * self.row_nbytes
        self.total_nbytes = self.n_experts * self.expert_nbytes
        view = buffer if isinstance(buffer, memoryview) else memoryview(buffer)
        if view.ndim != 1 or view.itemsize != 1:
            view = view.cast("B")
        if len(view) != self.total_nbytes:
            raise ExpertSliceError(
                f"buffer holds {len(view)} bytes but {self.n_experts} experts x {self.out_features} rows x "
                f"{self.row_nbytes} B/row = {self.total_nbytes} bytes", field="buffer")
        self._view = view
        self._released = False

    # -------------------------------------------------------------- geometry
    def __len__(self) -> int:
        return self.n_experts

    def _check(self, expert: Any) -> int:
        if isinstance(expert, bool) or not isinstance(expert, int):
            raise TypeError(f"expert id must be an int, got {type(expert).__name__}")
        if not 0 <= expert < self.n_experts:
            raise IndexError(f"expert {expert} out of range [0, {self.n_experts})")
        return expert

    def byte_range(self, expert: int) -> tuple:
        """``(start, end)`` of the expert inside the tensor (end exclusive)."""
        i = self._check(expert)
        start = i * self.expert_nbytes
        return start, start + self.expert_nbytes

    def file_offset(self, expert: int) -> Optional[int]:
        """Absolute file offset of the expert's first byte (needs ``base_offset``)."""
        start, _ = self.byte_range(expert)
        return None if self.base_offset is None else self.base_offset + start

    # ---------------------------------------------------------------- access
    def view(self, expert: int) -> memoryview:
        """Zero-copy, read-only bytes of one expert."""
        start, end = self.byte_range(expert)
        return self._view[start:end]

    def __getitem__(self, expert: int) -> ExpertSlice:
        start, end = self.byte_range(expert)
        return ExpertSlice(expert=expert, shape=(self.out_features, self.in_features), ggml_type=self.ggml_type,
                           start=start, nbytes=end - start, file_offset=self.file_offset(expert),
                           view=self._view[start:end])

    def __iter__(self) -> Iterator[ExpertSlice]:
        for i in range(self.n_experts):
            yield self[i]

    def row(self, expert: int, row: int) -> memoryview:
        """Zero-copy bytes of one output row of one expert."""
        start, _ = self.byte_range(expert)
        if isinstance(row, bool) or not isinstance(row, int) or not 0 <= row < self.out_features:
            raise IndexError(f"row {row!r} out of range [0, {self.out_features})")
        s = start + row * self.row_nbytes
        return self._view[s:s + self.row_nbytes]

    def gather(self, experts: Sequence[int]) -> list:
        """Views for the routed experts, in the given order (duplicates allowed)."""
        return [self.view(e) for e in experts]

    def describe(self) -> dict:
        return {"n_experts": self.n_experts, "shape": (self.out_features, self.in_features),
                "ggml_type": self.ggml_type.name, "expert_nbytes": self.expert_nbytes,
                "total_nbytes": self.total_nbytes, "base_offset": self.base_offset}

    # ------------------------------------------------------------- lifetime
    @property
    def released(self) -> bool:
        return self._released

    def release(self) -> None:
        """Drop this slicer's hold on the buffer so the source can close.

        Views already handed out must be released by their owners first; the
        underlying ``memoryview.release`` raises ``BufferError`` otherwise.
        """
        if not self._released:
            self._view.release()
            self._released = True

    def __enter__(self) -> "ExpertSlicer":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.release()


# --------------------------------------------------------------------------- source integration
def expert_tensor_names(layer: int) -> dict:
    """GGUF tensor names of one layer's stacked experts: ``{"gate": ..., "up": ..., "down": ...}``."""
    if isinstance(layer, bool) or not isinstance(layer, int) or layer < 0:
        raise ValueError(f"layer must be a non-negative integer, got {layer!r}")
    return {kind: f"blk.{layer}.{stem}.weight" for kind, stem in _KIND_TO_GGUF.items()}


def layers_with_experts(source: Any) -> list:
    """Sorted layer indices that have all three stacked expert tensors."""
    names = {t.name for t in source.list_tensors()}
    layers = set()
    for name in names:
        if name.startswith("blk.") and name.endswith(".ffn_gate_exps.weight"):
            idx = name.split(".")[1]
            if idx.isdigit() and all(n in names for n in expert_tensor_names(int(idx)).values()):
                layers.add(int(idx))
    return sorted(layers)


def from_source(source: Any, name: str, *, n_experts: Optional[int] = None,
                shape_order: str = "ggml") -> ExpertSlicer:
    """Build an :class:`ExpertSlicer` for tensor ``name`` of a TensorSource.

    ``shape_order="ggml"`` expects the on-disk dims ``(in, out, n_experts)``;
    ``"torch"`` expects ``(n_experts, out, in)``; ``"auto"`` picks whichever
    axis matches ``n_experts`` (ggml wins when both do, being GGUF's native order).
    """
    if shape_order not in ("ggml", "torch", "auto"):
        raise ValueError("shape_order must be 'ggml', 'torch' or 'auto'")
    infos = {t.name: t for t in source.list_tensors()}
    if name not in infos:
        raise ExpertSliceError(f"tensor {name!r} not found", field="name")
    info = infos[name]
    shape = tuple(int(d) for d in info.shape)
    if len(shape) != 3:
        raise ExpertSliceError(f"{name!r} has {len(shape)} dims {shape}; stacked experts need 3", field="shape")
    order = shape_order
    if order == "auto":
        if n_experts is not None and shape[2] == n_experts:
            order = "ggml"
        elif n_experts is not None and shape[0] == n_experts:
            order = "torch"
        else:
            order = "ggml"
    if order == "ggml":
        in_f, out_f, n = shape
    else:
        n, out_f, in_f = shape
    if n_experts is not None and n != n_experts:
        raise ExpertSliceError(f"{name!r} stacks {n} experts but {n_experts} were expected", field="n_experts")
    base = None
    if hasattr(source, "tensor_byte_range"):
        base = source.tensor_byte_range(name)[0]
    return ExpertSlicer(source.read_tensor_view(name), n_experts=n, out_features=out_f, in_features=in_f,
                        ggml_type=info.dtype, base_offset=base)


def slice_layer(source: Any, layer: int, *, n_experts: Optional[int] = None,
                shape_order: str = "ggml") -> Mapping[str, ExpertSlicer]:
    """Slicers for gate/up/down of one layer; all three must agree on the expert count."""
    slicers = {kind: from_source(source, tname, n_experts=n_experts, shape_order=shape_order)
               for kind, tname in expert_tensor_names(layer).items()}
    counts = {k: s.n_experts for k, s in slicers.items()}
    if len(set(counts.values())) != 1:
        raise ExpertSliceError(f"layer {layer}: gate/up/down disagree on expert count: {counts}", field="n_experts")
    return slicers


# --------------------------------------------------------------------------- CLI
def main(argv: Optional[list] = None) -> int:
    """``python -m atlas.moe.expert_slice MODEL.gguf`` lists every layer's stacked experts."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 1:
        print("usage: python -m atlas.moe.expert_slice MODEL.gguf", file=sys.stderr)
        return 2
    from atlas.sources.gguf_source import GgufTensorSource

    lines = []
    with GgufTensorSource(argv[0], packed_quants=True) as src:
        for layer in layers_with_experts(src):
            for kind, sl in slice_layer(src, layer).items():
                with sl:  # release the mapping hold before the source closes
                    d = sl.describe()
                    lines.append(f"layer {layer:>3} {kind:<4} experts={d['n_experts']} shape={d['shape']} "
                                 f"type={d['ggml_type']} expert_bytes={d['expert_nbytes']} "
                                 f"first_offset={sl.file_offset(0)}")
    if not lines:
        print("no stacked expert tensors found", file=sys.stderr)
        return 1
    print("\n".join(lines))
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    sys.exit(main())
