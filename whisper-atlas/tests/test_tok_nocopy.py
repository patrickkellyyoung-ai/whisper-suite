"""ATLAS-098: tokenizer zero-copy asset audit.

Acceptance: "Zero files written." Tokenizer discovery (`atlas.tokenizer.discover`) must locate
tokenizer/vocab assets BY REFERENCE and never copy, write, move or touch any model or vocab file.

Proved four independent ways:
  1. RUNTIME GUARD   every write-capable Python I/O entry point is patched; any attempt is recorded.
  2. TREE SNAPSHOTS  before/after (path, size, mtime_ns, sha256) of the model dir, the fixtures and a
                     private temp dir that discovery would use for scratch copies - all identical.
  3. STATIC AUDIT    an AST scan of discover.py finds no copy/move/write calls or write-mode open().
  4. REFERENCE       every returned path is the original file (os.path.samefile), never a duplicate.
Negative controls run the same machinery against deliberately copying code and must FAIL it.

Run:  python tests/test_tok_nocopy.py   -> prints "ATLAS-098 PASS"
"""
from __future__ import annotations

import ast
import builtins
import contextlib
import hashlib
import io
import json
import os
import shutil
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

WS = Path(__file__).resolve().parent.parent
if str(WS) not in sys.path:
    sys.path.insert(0, str(WS))

from atlas.nocopy_audit import NoCopyAudit  # noqa: E402
from atlas.tokenizer import discover as discover_mod  # noqa: E402
from atlas.tokenizer.discover import TokenizerAssets, discover_tokenizer  # noqa: E402
from atlas.tokenizer.gguf_tok import KEY_MERGES, KEY_MODEL, KEY_TOKENS, bytes_to_unicode, write_tokenizer_gguf  # noqa: E402

FX = WS / "fixtures"
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC


class WriteAttempt(PermissionError):
    pass


class WriteGuard(contextlib.AbstractContextManager):
    """Patches write-capable APIs; records and blocks every attempt."""

    def __init__(self) -> None:
        self.attempts: list[str] = []
        self._stack = contextlib.ExitStack()

    def _deny(self, what: str):
        def fn(*a, **k):
            self.attempts.append(f"{what}{tuple(str(x) for x in a[:2])}")
            raise WriteAttempt(f"write blocked: {what}")
        return fn

    def _open(self, real, what):
        def fn(file, mode="r", *a, **k):
            if isinstance(mode, str) and any(c in mode for c in "wax+"):
                self.attempts.append(f"{what}({file!s}, {mode!r})")
                raise WriteAttempt(f"write blocked: {what} mode {mode}")
            return real(file, mode, *a, **k)
        return fn

    def __enter__(self) -> "WriteGuard":
        real_open, real_os_open = builtins.open, os.open

        def os_open(path, flags, *a, **k):
            if flags & _WRITE_FLAGS:
                self.attempts.append(f"os.open({path!s}, flags={flags})")
                raise WriteAttempt("write blocked: os.open")
            return real_os_open(path, flags, *a, **k)

        p = self._stack.enter_context
        p(mock.patch.object(builtins, "open", self._open(real_open, "open")))
        p(mock.patch.object(io, "open", self._open(real_open, "io.open")))
        p(mock.patch.object(os, "open", os_open))
        for mod, names in (
            (os, ("mkdir", "makedirs", "remove", "unlink", "rename", "replace", "rmdir", "link", "symlink", "utime", "truncate", "chmod")),
            (shutil, ("copyfile", "copy", "copy2", "copytree", "copyfileobj", "move", "rmtree")),
        ):
            for n in names:
                p(mock.patch.object(mod, n, self._deny(f"{mod.__name__}.{n}")))
        return self

    def __exit__(self, *exc) -> None:
        self._stack.close()


def tree_state(root: Path, hash_files: bool = True) -> dict[str, tuple]:
    out = {}
    for dp, _d, files in os.walk(root):
        for n in files:
            p = Path(dp) / n
            st = p.stat()
            digest = hashlib.sha256(p.read_bytes()).hexdigest() if hash_files else ""
            out[p.relative_to(root).as_posix()] = (st.st_size, st.st_mtime_ns, digest)
    return out


def make_models(root: Path) -> dict[str, Path]:
    """Synthetic model directories covering every discovery branch. Tiny files, no real weights."""
    b2u = bytes_to_unicode()
    byte_tokens = [b2u[b] for b in range(256)]
    dirs: dict[str, Path] = {}

    def mk(name: str) -> Path:
        d = root / name
        d.mkdir()
        dirs[name] = d
        return d

    d = mk("hf")
    (d / "model.safetensors").write_bytes(struct.pack("<Q", 2) + b"{}")
    (d / "tokenizer.json").write_text(json.dumps({"model": {"type": "BPE", "vocab": {"a": 0}}}), encoding="utf-8")
    (d / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<s>"}), encoding="utf-8")
    (d / "special_tokens_map.json").write_text(json.dumps({"eos_token": "</s>"}), encoding="utf-8")
    (d / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")

    d = mk("bpe")
    (d / "model.safetensors").write_bytes(struct.pack("<Q", 2) + b"{}")
    (d / "vocab.json").write_text(json.dumps({"a": 0, "b": 1}), encoding="utf-8")
    (d / "merges.txt").write_text("#version: 0.2\na b\n", encoding="utf-8")

    d = mk("spm")
    (d / "model.safetensors").write_bytes(struct.pack("<Q", 2) + b"{}")
    (d / "tokenizer.model").write_bytes(b"\x0a\x03abc" * 20)

    d = mk("gguf_embedded")
    write_tokenizer_gguf(d / "model.gguf", {"general.architecture": "llama", KEY_MODEL: "gpt2", KEY_TOKENS: byte_tokens, KEY_MERGES: []})

    d = mk("both")
    write_tokenizer_gguf(d / "model.gguf", {"general.architecture": "llama", KEY_MODEL: "gpt2", KEY_TOKENS: byte_tokens, KEY_MERGES: []})
    (d / "tokenizer.json").write_text(json.dumps({"model": {}}), encoding="utf-8")

    d = mk("malformed")
    (d / "model.safetensors").write_bytes(struct.pack("<Q", 2) + b"{}")
    (d / "tokenizer.json").write_text("{ this is not json", encoding="utf-8")
    (d / "tokenizer_config.json").write_text("[1, 2, 3]", encoding="utf-8")

    d = mk("bare")
    (d / "model.safetensors").write_bytes(struct.pack("<Q", 2) + b"{}")
    return dirs


def all_targets(dirs: dict[str, Path]) -> list[Path]:
    t: list[Path] = []
    for name, d in dirs.items():
        t.append(d)
        t.extend(f for f in sorted(d.iterdir()) if f.suffix in (".gguf", ".safetensors"))
    for model in ("golden_llama_tiny", "golden_qwen2_tiny"):
        base = FX / model
        t.append(base)
        t.extend(p for p in (base / "model_f32.gguf", base / "model_q8_0.gguf") if p.is_file())
        t.extend(p for p in (base / "single_safetensors", base / "sharded_safetensors") if p.is_dir())
    t.append(FX / "golden_llama_tiny" / "corrupt" / "bad_magic.gguf")
    t.append(FX / "golden_llama_tiny" / "corrupt" / "truncated.gguf")
    t.append(Path("does-not-exist-xyz"))
    return t


BANNED_CALLS = {"copy", "copy2", "copyfile", "copyfileobj", "copytree", "move", "rename", "replace", "write_text", "write_bytes",
                "mkdir", "makedirs", "symlink_to", "hardlink_to", "touch", "unlink", "remove", "rmtree", "link", "symlink",
                "mkstemp", "mkdtemp", "NamedTemporaryFile", "TemporaryDirectory", "TemporaryFile", "dump"}


def static_write_calls(source_path: Path) -> list[str]:
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    hits: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        name = fn.attr if isinstance(fn, ast.Attribute) else fn.id if isinstance(fn, ast.Name) else None
        if name in BANNED_CALLS:
            hits.append(f"line {node.lineno}: {name}()")
        if name == "open":
            modes = [a.value for a in node.args[1:2] if isinstance(a, ast.Constant)] + [k.value.value for k in node.keywords if k.arg == "mode" and isinstance(k.value, ast.Constant)]
            if any(isinstance(m, str) and any(c in m for c in "wax+") for m in modes):
                hits.append(f"line {node.lineno}: open(write mode)")
    return hits


class TokenizerZeroCopy(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self._tmp.name)
        self.models_root = self.root / "models"
        self.models_root.mkdir()
        self.scratch = self.root / "private_tmp"
        self.scratch.mkdir()
        self.dirs = make_models(self.models_root)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    @contextlib.contextmanager
    def private_tempdir(self):
        old = (tempfile.tempdir, os.environ.get("TMP"), os.environ.get("TEMP"), os.environ.get("TMPDIR"))
        tempfile.tempdir = str(self.scratch)
        os.environ.update(TMP=str(self.scratch), TEMP=str(self.scratch), TMPDIR=str(self.scratch))
        try:
            yield
        finally:
            tempfile.tempdir = old[0]
            for k, v in zip(("TMP", "TEMP", "TMPDIR"), old[1:]):
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    # -- 1+2: guard and snapshots over every layout --------------------------------------------
    def test_discovery_writes_zero_files_across_all_layouts(self) -> None:
        targets = all_targets(self.dirs)
        before_models, before_fx = tree_state(self.models_root), tree_state(FX)
        guard = WriteGuard()
        results: list[TokenizerAssets] = []
        with self.private_tempdir(), NoCopyAudit(self.models_root) as a_models, NoCopyAudit(FX) as a_fx, guard:
            for t in targets:
                results.append(discover_tokenizer(t))
        self.assertEqual(guard.attempts, [], f"discovery attempted writes: {guard.attempts}")
        self.assertEqual(os.listdir(self.scratch), [], "discovery wrote scratch files to the temp dir")
        self.assertTrue(a_models.report.ok and a_fx.report.ok)
        for rep in (a_models.report, a_fx.report):
            self.assertEqual((rep.added, rep.removed, rep.modified), ([], [], []))
        self.assertEqual(tree_state(self.models_root), before_models)  # incl. sha256 and mtime
        self.assertEqual(tree_state(FX), before_fx)
        self.assertEqual(len(results), len(targets))

    # -- the audit is not vacuous: discovery actually did its job ----------------------------------------
    def test_discovery_results_are_correct_while_writing_nothing(self) -> None:
        d = self.dirs
        with WriteGuard() as g:
            r = {k: discover_tokenizer(v) for k, v in d.items()}
            gguf_file = discover_tokenizer(d["gguf_embedded"] / "model.gguf")
        self.assertEqual(g.attempts, [])
        self.assertEqual(r["hf"].source, "hf_tokenizer_json")
        self.assertTrue(r["hf"].tokenizer_config and r["hf"].special_tokens_map and r["hf"].chat_template_jinja)
        self.assertEqual(r["bpe"].source, "bpe_files")
        self.assertEqual(r["spm"].source, "sentencepiece")
        self.assertEqual((r["gguf_embedded"].source, r["gguf_embedded"].gguf_token_count), ("gguf_embedded", 256))
        self.assertEqual(gguf_file.source, "gguf_embedded")
        self.assertEqual(r["both"].source, "hf_tokenizer_json")  # tokenizer.json outranks embedded vocab
        self.assertEqual(r["bare"].source, "none")
        self.assertIsNone(r["malformed"].tokenizer_json)
        self.assertTrue(any("tokenizer.json" in i for i in r["malformed"].issues))
        for name in ("golden_llama_tiny", "golden_qwen2_tiny"):
            res = discover_tokenizer(FX / name / "model_f32.gguf")
            self.assertEqual((res.source, res.gguf_embedded), ("none", False), name)  # fixtures ship no tokenizer

    # -- 4: by reference ------------------------------------------------------------------------------------------
    def test_returned_paths_are_the_original_files_not_copies(self) -> None:
        for name in ("hf", "bpe", "spm", "gguf_embedded", "both"):
            d = self.dirs[name]
            res = discover_tokenizer(d)
            self.assertTrue(res.paths() or res.gguf_embedded, name)
            for p in res.paths():
                self.assertTrue(os.path.samefile(p, d / Path(p).name), f"{name}: {p} is not the original")
                self.assertEqual(Path(p).resolve().parent, d.resolve(), f"{name}: {p} is outside the model dir")
        res = discover_tokenizer(self.dirs["gguf_embedded"] / "model.gguf")
        self.assertTrue(os.path.samefile(res.model_file, self.dirs["gguf_embedded"] / "model.gguf"))

    def test_discovery_never_changes_a_single_byte_of_any_asset(self) -> None:
        for name, d in self.dirs.items():
            files = {f: hashlib.sha256(f.read_bytes()).hexdigest() for f in d.iterdir()}
            before_stat = {f: (f.stat().st_size, f.stat().st_mtime_ns) for f in d.iterdir()}
            for _ in range(3):
                discover_tokenizer(d)
            self.assertEqual({f: hashlib.sha256(f.read_bytes()).hexdigest() for f in d.iterdir()}, files, name)
            self.assertEqual({f: (f.stat().st_size, f.stat().st_mtime_ns) for f in d.iterdir()}, before_stat, name)

    def test_failing_discovery_also_writes_nothing(self) -> None:
        with WriteGuard() as g, self.private_tempdir():
            for bad in (Path("nope"), self.dirs["malformed"], FX / "golden_llama_tiny" / "corrupt" / "bad_magic.gguf", FX / "golden_llama_tiny" / "corrupt" / "truncated.gguf"):
                discover_tokenizer(bad)
            discover_tokenizer(12345)  # type: ignore[arg-type]
        self.assertEqual(g.attempts, [])
        self.assertEqual(os.listdir(self.scratch), [])

    # -- 3: static audit ------------------------------------------------------------------------------------------------
    def test_static_audit_of_discover_module_finds_no_write_calls(self) -> None:
        src = Path(discover_mod.__file__)
        hits = [h for h in static_write_calls(src) if "line" in h]
        # main() is a demo harness (not discovery): it builds its own temp fixture. Everything else must be clean.
        tree = ast.parse(src.read_text(encoding="utf-8"))
        main_range = next((n.lineno, n.end_lineno) for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "main")
        offending = [h for h in hits if not (main_range[0] <= int(h.split()[1].rstrip(":")) <= main_range[1])]
        self.assertEqual(offending, [], f"write/copy calls outside main(): {offending}")
        discover_fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "discover_tokenizer")
        self.assertGreater(len(list(ast.walk(discover_fn))), 50)  # we really scanned the function

    # -- negative controls: the audit can fail ------------------------------------------------------------------------
    def test_control_runtime_guard_catches_a_copying_implementation(self) -> None:
        d = self.dirs["gguf_embedded"]

        def copying_discover(path: Path) -> None:
            discover_tokenizer(path)
            shutil.copyfile(d / "model.gguf", self.scratch / "model.gguf")

        g = WriteGuard()
        with g:
            with self.assertRaises(WriteAttempt):
                copying_discover(d)
        self.assertTrue(any("copyfile" in a for a in g.attempts))

        g2 = WriteGuard()
        with g2:
            with self.assertRaises(WriteAttempt):
                (d / "tokenizer_cache.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(WriteAttempt):
                os.close(os.open(self.scratch / "x", os.O_CREAT | os.O_WRONLY))
        self.assertEqual(len(g2.attempts), 2)

    def test_control_snapshots_catch_a_real_copy_and_a_touch(self) -> None:
        d = self.dirs["gguf_embedded"]
        with NoCopyAudit(self.models_root) as audit:
            shutil.copyfile(d / "model.gguf", d / "vocab_copy.bin")  # same size as an existing weight file
        self.assertFalse(audit.report.ok)
        self.assertEqual(audit.report.added, ["gguf_embedded/vocab_copy.bin"])
        self.assertTrue(any("weight file added: gguf_embedded/vocab_copy.bin" in v for v in audit.report.violations), audit.report.violations)
        (d / "vocab_copy.bin").unlink()
        before = tree_state(self.models_root)
        os.utime(d / "model.gguf", ns=(1_000_000_000, 1_000_000_000))
        self.assertNotEqual(tree_state(self.models_root), before)

    def test_control_static_audit_flags_copy_and_write_open(self) -> None:
        bad = self.root / "bad_discover.py"
        bad.write_text("import shutil\ndef f(a, b):\n    shutil.copy(a, b)\n    open(b, 'wb').write(b'x')\n    open(a)\n", encoding="utf-8")
        hits = static_write_calls(bad)
        self.assertEqual(len(hits), 2)
        self.assertTrue(any("copy()" in h for h in hits) and any("open(write mode)" in h for h in hits))


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TokenizerZeroCopy)
    result = unittest.TextTestRunner(verbosity=2, stream=sys.stdout).run(suite)
    ok = result.wasSuccessful() and result.testsRun >= 8 and not result.skipped
    print(f"ATLAS-098 {'PASS' if ok else 'FAIL'} ({result.testsRun} tests, {len(result.skipped)} skipped)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
