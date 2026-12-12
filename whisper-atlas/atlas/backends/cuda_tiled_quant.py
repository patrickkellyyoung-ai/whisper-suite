"""ATLAS-352: Chunked tile dequant-GEMM for large prefill batches."""

from __future__ import annotations

import torch

from atlas.backends.cuda_iq4_nl import IQ4_NL_BLOCK_BYTES, QK_IQ4_NL, dequantize_iq4_nl_cuda

MAX_SCRATCH_BYTES = 64 * 1024 * 1024  # 64 MB cap


def tiled_linear_iq4_nl_cuda(
    x: torch.Tensor,
    w_bytes: torch.Tensor,
    n_rows: int,
    k: int,
    max_scratch_bytes: int = MAX_SCRATCH_BYTES,
) -> tuple[torch.Tensor, int]:
    """Tile output rows during prefill so scratchpad VRAM stays bounded under `max_scratch_bytes`.

    Returns `(output [batch, n_rows], tile_rows_used)`.
    """
    assert x.is_cuda and w_bytes.is_cuda
    assert k % QK_IQ4_NL == 0
    bytes_per_row_f32 = k * 4
    tile_rows = max(1, min(n_rows, max_scratch_bytes // bytes_per_row_f32))

    row_bytes_q = (k // QK_IQ4_NL) * IQ4_NL_BLOCK_BYTES
    w_2d = w_bytes.view(n_rows, row_bytes_q)

    chunks = []
    for start in range(0, n_rows, tile_rows):
        end = min(n_rows, start + tile_rows)
        w_tile = dequantize_iq4_nl_cuda(w_2d[start:end].contiguous(), end - start, k)
        chunks.append(torch.matmul(x, w_tile.t()))
        del w_tile

    return torch.cat(chunks, dim=-1), tile_rows
