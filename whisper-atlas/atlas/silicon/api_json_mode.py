"""OpenAI response_format policy for explicitly bound Pure-Silicon decoders.

Reuse the existing incremental JSON/schema parser for allowed token IDs and
the native NVRTC grammar mask before sampling. Unsupported schema constraints
are errors, never ignored. A server must bind this policy to its own logits
producer; unrelated legacy HTTP handlers are not silently retrofitted.
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.pop(0)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import copy
import json
import math
import re
from collections.abc import Callable, Sequence
from contextlib import nullcontext

import torch

from atlas.sampling.grammar import JsonGrammarError, JsonGrammarMask
from atlas.silicon.grammar_mask import GrammarMasker

_TYPES = {"object", "array", "string", "number", "integer", "boolean", "null"}
_KEYS = {"type", "properties", "required", "additionalProperties", "items", "enum", "const",
         "minItems", "maxItems", "minProperties", "maxProperties", "minLength", "maxLength",
         "minimum", "maximum", "title", "description", "$schema"}


def _validate_schema(node, strict: bool, path: str = "$", depth: int = 0) -> None:
    if depth > 32:
        raise ValueError("JSON schema nesting exceeds 32")
    if isinstance(node, bool):
        return
    if not isinstance(node, dict) or set(node) - _KEYS:
        raise ValueError(f"unsupported JSON schema node or keyword at {path}")
    for key in ("title", "description", "$schema"):
        if key in node and not isinstance(node[key], str):
            raise ValueError(f"{key} must be a string at {path}")
    kind = node.get("type")
    types = [kind] if isinstance(kind, str) else kind
    if types is not None and (not isinstance(types, list) or not types
                              or any(not isinstance(t, str) or t not in _TYPES for t in types)):
        raise ValueError(f"invalid JSON schema type at {path}")
    properties = node.get("properties", {})
    if not isinstance(properties, dict) or any(not isinstance(key, str) for key in properties):
        raise ValueError(f"properties must be a string-keyed object at {path}")
    required = node.get("required", [])
    if (not isinstance(required, list) or any(not isinstance(key, str) for key in required)
            or len(set(required)) != len(required) or not set(required) <= set(properties)):
        raise ValueError(f"required must name distinct declared properties at {path}")
    if strict and types and "object" in types:
        if node.get("additionalProperties") is not False or set(required) != set(properties):
            raise ValueError(f"strict objects require all properties and additionalProperties=false at {path}")
    for key in ("minItems", "maxItems", "minProperties", "maxProperties", "minLength", "maxLength"):
        if key in node and (type(node[key]) is not int or node[key] < 0):
            raise ValueError(f"{key} must be a nonnegative integer at {path}")
    for key in ("minimum", "maximum"):
        if key in node and (isinstance(node[key], bool) or not isinstance(node[key], (int, float))
                            or not math.isfinite(node[key])):
            raise ValueError(f"{key} must be finite at {path}")
    for low, high in (("minItems", "maxItems"), ("minProperties", "maxProperties"),
                      ("minLength", "maxLength"), ("minimum", "maximum")):
        if low in node and high in node and node[low] > node[high]:
            raise ValueError(f"contradictory bounds at {path}")
    if "enum" in node and (not isinstance(node["enum"], list) or not node["enum"]):
        raise ValueError(f"enum must be a nonempty array at {path}")
    for key in ("enum", "const"):
        if key in node:
            json.dumps(node[key], allow_nan=False)
    for key, value in properties.items():
        _validate_schema(value, strict, f"{path}.{key}", depth + 1)
    for key in ("items", "additionalProperties"):
        if key in node:
            _validate_schema(node[key], strict, f"{path}.{key}", depth + 1)


class JsonResponseConstraint:
    """Per-request JSON policy; token pieces must be real decoded vocabulary text.

    Empty pieces cannot advance JSON. A configured EOS token is allowed only
    after a complete document; all other empty pieces remain blocked.
    """

    def __init__(self, schema: dict, vocabulary: Sequence[str], *, device: str = "cuda:0",
                 eos_token_id: int | None = None, max_length: int = 100_000):
        if not isinstance(schema, dict) or schema.get("type") != "object":
            raise ValueError("OpenAI JSON schema root must declare type=object")
        schema = copy.deepcopy(schema)
        _validate_schema(schema, False)
        if isinstance(vocabulary, (str, bytes)):
            raise ValueError("vocabulary must be a sequence of token strings")
        self.vocabulary = tuple(vocabulary)
        if not self.vocabulary or any(not isinstance(piece, str) for piece in self.vocabulary):
            raise ValueError("vocabulary must contain token strings")
        if eos_token_id is not None and (type(eos_token_id) is not int
                                         or not 0 <= eos_token_id < len(self.vocabulary)):
            raise ValueError("EOS token ID is outside the vocabulary")
        if type(max_length) is not int or max_length < 1:
            raise ValueError("max_length must be positive")
        self.eos_token_id = eos_token_id
        self.device = torch.device(device)
        if self.device.type == "cuda":
            index = self.device.index if self.device.index is not None else torch.cuda.current_device()
            if not 0 <= index < torch.cuda.device_count():
                raise ValueError("CUDA device is unavailable")
            self.device = torch.device(f"cuda:{index}")
        elif self.device.type != "cpu":
            raise ValueError("JSON masking supports explicit CUDA or CPU devices")
        self._vocab_ids = [i for i, piece in enumerate(self.vocabulary) if piece and i != eos_token_id]
        self._dense_ids = {token: index for index, token in enumerate(self._vocab_ids)}
        self._grammar = JsonGrammarMask(schema, [self.vocabulary[i] for i in self._vocab_ids],
                                        max_length=max_length)
        self._native = GrammarMasker(str(self.device))
        self._finished = False

    def allowed_ids(self) -> list[int]:
        if self._finished:
            raise JsonGrammarError("JSON response has already stopped")
        allowed = [self._vocab_ids[i] for i in self._grammar.allowed_ids()]
        if self.eos_token_id is not None and self._grammar.is_complete():
            allowed.append(self.eos_token_id)
        return allowed

    def mask_logits(self, logits: torch.Tensor) -> torch.Tensor:
        if not isinstance(logits, torch.Tensor):
            raise TypeError("model logits must be a tensor")
        if (logits.ndim != 1 or len(logits) != len(self.vocabulary) or logits.device != self.device
                or not logits.is_floating_point() or logits.requires_grad):
            raise ValueError("logits must be an inference vector on the bound device matching vocabulary")
        if torch.isnan(logits).any() or torch.isposinf(logits).any():
            raise ValueError("model logits contain NaN or positive infinity")
        allowed = self.allowed_ids()
        if not allowed:
            raise JsonGrammarError("no vocabulary token can continue schema-valid JSON")
        context = torch.cuda.device(self.device) if self.device.type == "cuda" else nullcontext()
        with context:
            ids = torch.arange(len(self.vocabulary), dtype=torch.int32, device=self.device)
            allowed_tensor = torch.tensor(allowed, dtype=torch.int32, device=self.device)
            mask = self._native.apply_mask(ids, allowed_tensor)
            result = logits.masked_fill(mask == 0, -math.inf)
            if not torch.isfinite(result).any():
                raise JsonGrammarError("model assigns no finite score to schema-valid continuation")
            return result

    def accept(self, token_id: int) -> None:
        if type(token_id) is not int or not 0 <= token_id < len(self.vocabulary):
            raise ValueError("token ID is outside the vocabulary")
        if self._finished:
            raise JsonGrammarError("JSON response has already stopped")
        if token_id == self.eos_token_id:
            if not self._grammar.is_complete():
                raise JsonGrammarError("EOS is forbidden before complete JSON")
            self._finished = True
        elif token_id not in self._dense_ids:
            raise JsonGrammarError("empty token cannot advance JSON")
        else:
            self._grammar.accept(self._dense_ids[token_id])

    @property
    def text(self) -> str:
        return self._grammar.text

    def is_complete(self) -> bool:
        return self._grammar.is_complete()

    def finish(self) -> dict:
        if not self.is_complete():
            raise JsonGrammarError("JSON response is incomplete")
        self._grammar.grammar.finalize()
        value = json.loads(self.text)
        if not isinstance(value, dict):
            raise JsonGrammarError("OpenAI JSON responses must be objects")
        return value


def response_constraint(response_format, vocabulary: Sequence[str], *, device: str = "cuda:0",
                        eos_token_id: int | None = None) -> JsonResponseConstraint | None:
    if response_format is None:
        return None
    if not isinstance(response_format, dict) or set(response_format) - {"type", "json_schema"}:
        raise ValueError("response_format must be an OpenAI format object")
    kind = response_format.get("type")
    if kind == "text":
        if set(response_format) != {"type"}:
            raise ValueError("text response_format cannot carry a schema")
        return None
    if kind == "json_object":
        if set(response_format) != {"type"}:
            raise ValueError("json_object response_format cannot carry a schema")
        schema = {"type": "object"}
    elif kind == "json_schema":
        specification = response_format.get("json_schema")
        if (not isinstance(specification, dict)
                or set(specification) - {"name", "description", "strict", "schema"}):
            raise ValueError("json_schema must carry name/schema and optional description/strict")
        name = specification.get("name")
        if not isinstance(name, str) or re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name) is None:
            raise ValueError("json_schema name must be 1..64 letters, digits, underscores or hyphens")
        if "description" in specification and not isinstance(specification["description"], str):
            raise ValueError("json_schema description must be a string")
        strict = specification.get("strict", False)
        if type(strict) is not bool:
            raise ValueError("json_schema strict must be boolean")
        schema = copy.deepcopy(specification.get("schema"))
        if not isinstance(schema, dict) or schema.get("type") != "object":
            raise ValueError("OpenAI json_schema root must declare type=object")
        _validate_schema(schema, strict)
    else:
        raise ValueError("unsupported response_format type")
    return JsonResponseConstraint(schema, vocabulary, device=device, eos_token_id=eos_token_id)


def generate_json(model: Callable[[tuple[int, ...]], torch.Tensor], prompt: Sequence[int],
                  vocabulary: Sequence[str], response_format: dict, *, device: str = "cuda:0",
                  eos_token_id: int | None = None, max_tokens: int = 256) -> dict:
    if not callable(model) or type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("bind a logits producer and a positive token budget")
    context = tuple(prompt)
    if any(type(token) is not int or token < 0 for token in context):
        raise ValueError("prompt must contain nonnegative token IDs")
    policy = response_constraint(response_format, vocabulary, device=device, eos_token_id=eos_token_id)
    if policy is None:
        raise ValueError("generate_json requires a JSON response_format")
    generated = []
    reason = "length"
    for _ in range(max_tokens):
        logits = policy.mask_logits(model(context + tuple(generated)))
        token = int(torch.argmax(logits).item())
        policy.accept(token)
        generated.append(token)
        if token == eos_token_id or (eos_token_id is None and policy.is_complete()):
            reason = "stop"
            break
    return {"content": policy.text, "parsed": policy.finish(), "token_ids": generated,
            "finish_reason": reason}


def main() -> int:
    import pytest
    code = pytest.main([str(Path(__file__).resolve().parents[2] / "tests" / "silicon" /
                           "test_silicon_128_api_json_mode.py"), "-q"])
    if code == 0:
        print("SILICON-128 PASS")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
