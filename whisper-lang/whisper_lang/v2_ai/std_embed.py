"""Whisper's native ATLAS vector embedding primitive."""
from __future__ import annotations

import math
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from whisper_lang.v2_ai.std_atlas import AtlasInferenceError, post_atlas_json


def embed(model: str, text: str, *, base_url: str | None = None, timeout: float = 30) -> list[float]:
    """Return the finite numeric vector for a single text input."""
    if not isinstance(model, str) or not model.strip():
        raise ValueError("ATLAS model must be a nonempty string")
    if not isinstance(text, str) or not text:
        raise ValueError("ATLAS embedding input must be a nonempty string")
    reply = post_atlas_json(
        "/v1/embeddings", {"model": model, "input": text, "encoding_format": "float"},
        base_url=base_url, timeout=timeout,
    )
    rows = reply.get("data") if isinstance(reply, dict) else None
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
        raise AtlasInferenceError("ATLAS response must contain one embedding")
    entry = rows[0]
    index = entry.get("index")
    if type(index) is not int or index != 0:
        raise AtlasInferenceError("ATLAS embedding index must be zero for a single input")
    coordinates = entry.get("embedding")
    if not isinstance(coordinates, list) or not coordinates:
        raise AtlasInferenceError("ATLAS embedding must be a nonempty vector")
    vector = []
    for coordinate in coordinates:
        if type(coordinate) not in (int, float):
            raise AtlasInferenceError("ATLAS embedding contains a nonnumeric coordinate")
        try:
            value = float(coordinate)
        except OverflowError as exc:
            raise AtlasInferenceError("ATLAS embedding contains an out-of-range coordinate") from exc
        if not math.isfinite(value):
            raise AtlasInferenceError("ATLAS embedding contains a nonfinite coordinate")
        vector.append(value)
    return vector


def main() -> int:
    import pytest

    tests = Path(__file__).with_name("test_whisp2_008_std_embed.py")
    result = pytest.main([str(tests), "-q", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("WHISP2-008-R2 ATLAS EMBED PASSED")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
