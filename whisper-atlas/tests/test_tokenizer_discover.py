"""Tests for ATLAS-085 tokenizer asset discovery."""
import json
import os
import shutil
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from atlas.nocopy_audit import NoCopyAudit  # noqa: E402
from atlas.source_monitor import _make_link  # noqa: E402
from atlas.tokenizer import discover as dsc  # noqa: E402
from atlas.tokenizer.discover import discover_tokenizer  # noqa: E402

FX = Path(__file__).resolve().parents[1] / "fixtures" / "golden_llama_tiny"


def _s(x):
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def write_gguf(path, tokens=None):
    """Real minimal GGUF v3: general.architecture (+ optional tokenizer.ggml.tokens), no tensors."""
    kv = [(_s("general.architecture") + struct.pack("<I", 8) + _s("llama"))]
    if tokens is not None:
        kv.append(_s(dsc.GGUF_TOKENS_KEY) + struct.pack("<I", 9) + struct.pack("<IQ", 8, len(tokens))
                  + b"".join(_s(t) for t in tokens))
    Path(path).write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv)) + b"".join(kv))


class DiscoverTests(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp(prefix="atlas085_t_"))
        self.addCleanup(shutil.rmtree, self.d, True)
        self.model = self.d / "model.safetensors"
        self.model.write_bytes(b"\x00" * 16)

    def put(self, name, obj="{}"):
        p = self.d / name
        p.write_text(obj if isinstance(obj, str) else json.dumps(obj), encoding="utf-8")
        return p

    def test_golden_fixture_has_no_tokenizer_and_says_so(self):
        for target in (FX / "single_safetensors", FX / "sharded_safetensors", FX / "model_f32.gguf"):
            r = discover_tokenizer(target)
            self.assertEqual(r.source, "none", target)
            self.assertFalse(r.found)
            self.assertTrue(r.issues)

    def test_finds_sibling_json_assets_from_file_or_directory(self):
        tj = self.put("tokenizer.json", {"model": {"type": "BPE"}})
        tc = self.put("tokenizer_config.json", {"bos_token": "<s>"})
        sm = self.put("special_tokens_map.json", {"eos_token": "</s>"})
        for target in (self.model, self.d):
            r = discover_tokenizer(target)
            self.assertEqual(r.source, "hf_tokenizer_json")
            self.assertTrue(r.found)
            self.assertEqual(Path(r.tokenizer_json).resolve(), tj.resolve())
            self.assertEqual(Path(r.tokenizer_config).resolve(), tc.resolve())
            self.assertEqual(Path(r.special_tokens_map).resolve(), sm.resolve())
            self.assertEqual(len(r.paths()), 3)

    def test_nothing_is_copied_or_modified(self):
        self.put("tokenizer.json", {"model": {}})
        self.put("tokenizer_config.json", {})
        before = {p.name: p.read_bytes() for p in self.d.iterdir()}
        with NoCopyAudit(self.d) as a:
            r = discover_tokenizer(self.model)
        self.assertTrue(r.found)
        self.assertTrue(a.report.ok)
        self.assertEqual(a.report.added + a.report.modified + a.report.removed, [])
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.d.iterdir()})
        self.assertTrue(all(Path(p).parent == self.d.resolve() for p in r.paths()))

    def test_real_on_disk_tokenizer_fixture_is_found_and_is_a_consistent_bpe(self):
        side = FX.parent / "tokenizer_sidecar"
        with NoCopyAudit(side) as a:
            r = discover_tokenizer(side)
        self.assertTrue(a.report.ok)
        self.assertEqual(r.source, "hf_tokenizer_json")
        self.assertEqual(Path(r.tokenizer_json), (side / "tokenizer.json").resolve())
        data = json.loads(Path(r.tokenizer_json).read_text(encoding="utf-8"))
        vocab, merges = data["model"]["vocab"], data["model"]["merges"]
        for m in merges:  # every merge must build tokens that exist in the vocab
            left, right = m.split(" ")
            self.assertIn(left, vocab)
            self.assertIn(right, vocab)
            self.assertIn(left + right, vocab)
        self.assertEqual(sorted(vocab.values()), list(range(len(vocab))))

    def test_only_config_without_tokenizer_json_is_not_found(self):
        self.put("tokenizer_config.json", {"bos_token": "<s>"})
        r = discover_tokenizer(self.model)
        self.assertFalse(r.found)
        self.assertTrue(r.tokenizer_config)

    def test_malformed_tokenizer_json_is_reported_not_raised(self):
        self.put("tokenizer.json", "{ nope")
        r = discover_tokenizer(self.model)
        self.assertIsNone(r.tokenizer_json)
        self.assertEqual(r.source, "none")
        self.assertTrue(any("tokenizer.json" in i and "unreadable" in i for i in r.issues))

    def test_non_object_json_is_rejected(self):
        self.put("tokenizer.json", "[1,2]")
        r = discover_tokenizer(self.model)
        self.assertEqual(r.source, "none")
        self.assertTrue(any("not a JSON object" in i for i in r.issues))

    def test_bpe_files_and_sentencepiece_fallbacks_and_priority(self):
        self.put("vocab.json", {"a": 0})
        self.assertEqual(discover_tokenizer(self.model).source, "none")  # vocab alone is not enough
        self.put("merges.txt", "a b\n")
        self.assertEqual(discover_tokenizer(self.model).source, "bpe_files")
        (self.d / "tokenizer.model").write_bytes(b"\x0a\x00")
        self.assertEqual(discover_tokenizer(self.model).source, "bpe_files")  # bpe outranks sp
        os.remove(self.d / "vocab.json")
        self.assertEqual(discover_tokenizer(self.model).source, "sentencepiece")
        self.put("tokenizer.json", {"model": {}})
        self.assertEqual(discover_tokenizer(self.model).source, "hf_tokenizer_json")  # json wins

    def test_chat_template_jinja_is_located(self):
        self.put("tokenizer.json", {"model": {}})
        (self.d / "chat_template.jinja").write_text("{{ x }}")
        self.assertTrue(discover_tokenizer(self.model).chat_template_jinja.endswith("chat_template.jinja"))

    def test_gguf_embedded_vocab(self):
        g = self.d / "tiny.gguf"
        write_gguf(g, ["<unk>", "<s>", "</s>", "a", "b"])
        for target in (g, self.d):
            self.model.unlink(missing_ok=True)
            r = discover_tokenizer(target)
            self.assertEqual(r.source, "gguf_embedded", target)
            self.assertTrue(r.gguf_embedded)
            self.assertEqual(r.gguf_token_count, 5)

    def test_gguf_without_vocab_is_none_and_json_beats_embedded(self):
        g = self.d / "plain.gguf"
        write_gguf(g, None)
        r = discover_tokenizer(g)
        self.assertEqual((r.source, r.gguf_embedded, r.gguf_token_count), ("none", False, 0))
        write_gguf(g, ["a", "b"])
        self.put("tokenizer.json", {"model": {}})
        r = discover_tokenizer(g)
        self.assertEqual(r.source, "hf_tokenizer_json")
        self.assertEqual(r.gguf_token_count, 2)

    def test_corrupt_gguf_does_not_raise(self):
        g = self.d / "bad.gguf"
        g.write_bytes(b"GGUF\x03\x00")
        r = discover_tokenizer(g)
        self.assertEqual(r.source, "none")
        self.assertTrue(any("GGUF unreadable" in i for i in r.issues))

    def test_two_ggufs_in_directory_are_not_guessed(self):
        write_gguf(self.d / "a.gguf", ["x"])
        write_gguf(self.d / "b.gguf", ["y"])
        self.assertEqual(discover_tokenizer(self.d).source, "none")

    def test_assets_in_parent_directory_are_not_searched(self):
        sub = self.d / "weights"
        sub.mkdir()
        m = sub / "model.safetensors"
        m.write_bytes(b"\x00" * 8)
        self.put("tokenizer.json", {"model": {}})  # in parent only
        self.assertEqual(discover_tokenizer(m).source, "none")

    def test_asset_link_escaping_model_dir_is_refused(self):
        outside = Path(tempfile.mkdtemp(prefix="atlas085_out_"))
        self.addCleanup(shutil.rmtree, outside, True)
        (outside / "payload").mkdir()
        if not _make_link(str(outside / "payload"), str(self.d / "tokenizer.json")):
            self.skipTest("host cannot create links")
        r = discover_tokenizer(self.model)
        self.assertIsNone(r.tokenizer_json)
        self.assertTrue(any("OUTSIDE_ROOT" in i for i in r.issues))

    def test_bad_inputs_never_raise(self):
        for bad in (self.d / "ghost", None, 12):
            r = discover_tokenizer(bad)
            self.assertFalse(r.found)
            self.assertTrue(r.issues)

    def test_to_dict_is_json_serialisable(self):
        self.put("tokenizer.json", {"model": {}})
        d = discover_tokenizer(self.model).to_dict()
        self.assertTrue(json.loads(json.dumps(d))["found"])

    def test_cli_main(self):
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(dsc.main([]), 0)
        self.assertIn(dsc.PASS_TOKEN, buf.getvalue())
        self.put("tokenizer.json", {"model": {}})
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(dsc.main([str(self.model)]), 0)
            os.remove(self.d / "tokenizer.json")
            self.assertEqual(dsc.main([str(self.model)]), 1)


if __name__ == "__main__":
    unittest.main()
