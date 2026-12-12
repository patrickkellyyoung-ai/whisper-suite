"""Resolve BOS, EOS, and end-of-turn stop ids (ATLAS-089).

Llama-3 stops on ``<|end_of_text|>`` and ``<|eot_id|>``.
Qwen2 stops on the configured EOS id and ``<|im_end|>``.
Config and tokenizer maps override the built-in ids. Nothing is downloaded.
"""
from __future__ import annotations

import sys
from typing import Mapping, Optional, Sequence

# Public defaults used when a caller does not pass a config.
LLAMA3 = {
    "bos_token": "<|begin_of_text|>",
    "eos_token": "<|end_of_text|>",
    "eot_token": "<|eot_id|>",
    "bos_token_id": 128000,
    "eos_token_id": 128001,
    "eot_token_id": 128009,
}
QWEN2 = {
    "bos_token": None,
    "eos_token": "<|endoftext|>",
    "eot_token": "<|im_end|>",
    "bos_token_id": None,
    "eos_token_id": 151643,
    "eot_token_id": 151645,
    "im_start_token_id": 151644,
}

_FAMILIES = {
    "llama3": LLAMA3,
    "llama-3": LLAMA3,
    "qwen2": QWEN2,
}


class SpecialsError(ValueError):
    pass


def _family(architecture: str) -> dict:
    key = (architecture or "").strip().lower().replace("_", "-")
    if key not in _FAMILIES:
        raise SpecialsError(f"unsupported architecture {architecture!r}")
    return _FAMILIES[key]


def _lookup(token_to_id: Optional[Mapping[str, int]], token: Optional[str]) -> Optional[int]:
    if not token or not token_to_id:
        return None
    if token not in token_to_id:
        return None
    value = int(token_to_id[token])
    if value < 0:
        raise SpecialsError(f"negative id for {token}")
    return value


def resolve_specials(
    architecture: str,
    config: Optional[Mapping[str, object]] = None,
    token_to_id: Optional[Mapping[str, int]] = None,
) -> dict:
    """Return bos/eos/eot ids and the full stop-id list for one family."""
    base = _family(architecture)
    config = dict(config or {})
    bos_token = config.get("bos_token", base["bos_token"])
    eos_token = config.get("eos_token", base["eos_token"])
    eot_token = config.get("eot_token", base["eot_token"])

    def pick(id_key: str, token: Optional[str], fallback: Optional[int]) -> Optional[int]:
        if id_key in config and config[id_key] is not None:
            value = int(config[id_key])  # type: ignore[arg-type]
            if value < 0:
                raise SpecialsError(f"{id_key} must be >= 0")
            return value
        found = _lookup(token_to_id, token if isinstance(token, str) else None)
        if found is not None:
            return found
        return fallback

    bos_id = pick("bos_token_id", bos_token if isinstance(bos_token, str) else None, base["bos_token_id"])
    eos_id = pick("eos_token_id", eos_token if isinstance(eos_token, str) else None, base["eos_token_id"])
    eot_id = pick("eot_token_id", eot_token if isinstance(eot_token, str) else None, base["eot_token_id"])
    if eos_id is None:
        raise SpecialsError("eos id is required")
    if eot_id is None:
        raise SpecialsError("eot id is required")

    stop_ids: list[int] = []
    for token_id in (eos_id, eot_id):
        if token_id not in stop_ids:
            stop_ids.append(token_id)
    extra = config.get("additional_stop_ids") or ()
    if not isinstance(extra, (list, tuple)):
        raise SpecialsError("additional_stop_ids must be a list")
    for token_id in extra:
        value = int(token_id)
        if value < 0:
            raise SpecialsError("stop id must be >= 0")
        if value not in stop_ids:
            stop_ids.append(value)
    return {
        "architecture": architecture.strip().lower(),
        "bos_token_id": bos_id,
        "eos_token_id": eos_id,
        "eot_token_id": eot_id,
        "stop_token_ids": stop_ids,
    }


def _self_test() -> None:
    llama = resolve_specials("llama-3")
    assert llama["bos_token_id"] == 128000
    assert llama["eos_token_id"] == 128001
    assert llama["eot_token_id"] == 128009
    assert llama["stop_token_ids"] == [128001, 128009]

    qwen = resolve_specials("qwen2")
    assert qwen["eos_token_id"] == 151643
    assert qwen["eot_token_id"] == 151645
    assert 151645 in qwen["stop_token_ids"]
    assert 151643 in qwen["stop_token_ids"]
    assert qwen["bos_token_id"] is None

    overridden = resolve_specials(
        "Llama3",
        config={"eos_token_id": 7},
        token_to_id={"<|eot_id|>": 9, "<|begin_of_text|>": 1},
    )
    assert overridden["eos_token_id"] == 7
    assert overridden["eot_token_id"] == 9
    assert overridden["bos_token_id"] == 1
    assert overridden["stop_token_ids"] == [7, 9]

    try:
        resolve_specials("mistral")
        raise AssertionError("unknown family must fail")
    except SpecialsError:
        pass
    try:
        resolve_specials("qwen2", config={"eos_token_id": -1})
        raise AssertionError("negative eos must fail")
    except SpecialsError:
        pass
    print("ATLAS_089_OK")


def main(argv: Optional[Sequence[str]] = None) -> int:
    if argv is None and len(sys.argv) == 1:
        _self_test()
        return 0
    raise SystemExit("specials.py runs its self-test with no arguments")


if __name__ == "__main__":
    raise SystemExit(main())
