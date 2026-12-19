"""Discover GGUF-embedded chat templates without loading weights."""
from __future__ import annotations

import argparse
import json
import sys
import unittest
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.native.gguf.mmap_header import InvalidGGUFError, parse_header

DEFAULT_KEY = "tokenizer.chat_template"
MAX_TEMPLATE_CHARS = 200_000
MARKERS = {
    "llama3": ("<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"),
    "chatml": ("<|im_start|>", "<|im_end|>"),
    "gemma": ("<start_of_turn>", "<end_of_turn>"),
    "mistral-inst": ("[INST]", "[/INST]"),
}


@dataclass(frozen=True)
class DetectedTemplate:
    key: str
    family: str | None
    source: str

    def format(self, messages: list[dict], *, add_generation_prompt: bool = True) -> str:
        from atlas.tokenizer.gguf_chat_template import GgufChatTemplate

        return GgufChatTemplate(self.source).format(
            messages, add_generation_prompt=add_generation_prompt,
        )


def detect_metadata(metadata: Mapping, *, variant: str | None = None) -> DetectedTemplate | None:
    if variant is not None and (not variant or not all(c.isascii() and (c.isalnum() or c in "_-") for c in variant)):
        raise ValueError("Template variant must contain only ASCII letters, digits, underscores or hyphens")
    key = DEFAULT_KEY if variant is None else f"{DEFAULT_KEY}.{variant}"
    if key not in metadata:
        return None
    source = metadata[key]
    if not isinstance(source, str) or not source.strip() or len(source) > MAX_TEMPLATE_CHARS:
        raise ValueError(f"{key} must contain a nonempty template of at most {MAX_TEMPLATE_CHARS} characters")
    matches = [family for family, markers in MARKERS.items() if all(marker in source for marker in markers)]
    return DetectedTemplate(key, matches[0] if len(matches) == 1 else None, source)


def detect_gguf(path: Path, *, variant: str | None = None) -> DetectedTemplate | None:
    return detect_metadata(parse_header(path).metadata.raw, variant=variant)


class TemplateDetectionTests(unittest.TestCase):
    def test_reads_embedded_default_and_named_variant_from_gguf_bytes(self):
        import struct
        import tempfile

        def string(value: str) -> bytes:
            data = value.encode("utf-8")
            return struct.pack("<Q", len(data)) + data

        default = "{% for m in messages %}<|im_start|>{{ m.role }}:{{ m.content }}<|im_end|>{% endfor %}"
        tool = "[INST]{{ messages[0].content }}[/INST]"
        pairs = ((DEFAULT_KEY, default), (DEFAULT_KEY + ".tool_use", tool))
        data = b"GGUF" + struct.pack("<IQQ", 3, 0, len(pairs))
        data += b"".join(string(key) + struct.pack("<I", 8) + string(value) for key, value in pairs)
        data += b"\0" * (-len(data) % 32)
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "templates.gguf"
            path.write_bytes(data)
            detected = detect_gguf(path)
            self.assertEqual(detected.family, "chatml")
            messages = [{"role": "user", "content": "hello"}]
            self.assertEqual(detected.format(messages), "<|im_start|>user:hello<|im_end|>")
            self.assertEqual(detect_gguf(path, variant="tool_use").format(messages), "[INST]hello[/INST]")
            self.assertIsNone(detect_gguf(path, variant="not_present"))

    def test_missing_template_does_not_guess_from_real_llama_metadata(self):
        path = ROOT / "fixtures" / "golden_llama_tiny" / "model_f32.gguf"
        self.assertIsNone(detect_gguf(path))
        custom = "{{ messages[0].content }}"
        self.assertEqual(detect_metadata({DEFAULT_KEY: custom}).source, custom)
        self.assertIsNone(detect_metadata({DEFAULT_KEY: custom}).family)
        for invalid in (" ", 17, "x" * (MAX_TEMPLATE_CHARS + 1)):
            with self.subTest(value_type=type(invalid)), self.assertRaises(ValueError):
                detect_metadata({DEFAULT_KEY: invalid})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect", type=Path, help="print detected template metadata as JSON")
    parser.add_argument("--variant")
    args = parser.parse_args(argv)
    if args.inspect:
        try:
            template = detect_gguf(args.inspect, variant=args.variant)
        except (OSError, InvalidGGUFError, ValueError) as exc:
            print(f"GGUF template detection failed: {exc}", file=sys.stderr)
            return 2
        print(json.dumps({"found": template is not None, "key": template.key if template else None,
                          "family": template.family if template else None}, indent=2))
        return 0 if template else 1
    if args.variant is not None:
        parser.error("--variant requires --inspect")
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TemplateDetectionTests)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        return 1
    print("ATLAS3_111_R2_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
