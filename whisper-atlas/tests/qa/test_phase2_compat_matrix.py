import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GENERATOR = ROOT / "scripts" / "build_phase2_compat_matrix.py"
spec = importlib.util.spec_from_file_location("phase2_matrix_generator", GENERATOR)
generator = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = generator
spec.loader.exec_module(generator)


class Phase2CompatMatrixTests(unittest.TestCase):
    def test_real_python_pass_failure_skip_and_empty_never_forge_support(self):
        sources = {
            "pass": 'def test_tokens():\n    assert "a b".split() == ["a", "b"]\n',
            "fail": 'def test_tokens():\n    assert "a b".split() == ["WRONG"]\n',
            "skip": 'import pytest\n@pytest.mark.skip(reason="hardware unavailable")\ndef test_tokens():\n    assert 2 + 3 == 5\n',
            "empty": 'value = 17\n',
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, text in sources.items():
                source = root / f"test_{name}.py"
                source.write_text(text)
                entry = generator.run_suite(root, generator.Suite("architecture", name, source.name, ""), 20)
                with self.subTest(name=name):
                    self.assertEqual(entry["tested"], name == "pass")
                    if name == "pass":
                        self.assertEqual(entry["passed"], 1)
                        self.assertEqual(generator.validate_matrix({"entries": [entry], "tested_count": 1}, root), [])
                        source.write_text(text + "\n# changed after test\n")
                        self.assertTrue(generator.validate_matrix({"entries": [entry], "tested_count": 1}, root))

    def test_real_rust_filter_requires_nonzero_tests(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "src").mkdir()
            (root / "Cargo.toml").write_text(
                '[package]\nname="phase2_matrix_fixture"\nversion="0.1.0"\nedition="2021"\n')
            source = root / "src" / "lib.rs"
            source.write_text('pub fn add(a:i32,b:i32)->i32 {a+b}\n'
                              '#[test] fn test_add(){assert_eq!(add(3,4),7);}\n')
            entry = generator.run_suite(root, generator.Suite("quantization", "fixture", str(Path("src") / "lib.rs"), "test_add"), 30)
            self.assertTrue(entry["tested"], entry.get("output"))
            empty = generator.run_suite(root, generator.Suite("quantization", "empty", str(Path("src") / "lib.rs"), "missing_test"), 30)
            self.assertFalse(empty["tested"])
            self.assertEqual(empty["passed"], 0)

    def test_output_tampering_rejected_and_phase1_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "test_good.py"
            source.write_text('def test_sum():\n    assert sum([2,3]) == 5\n')
            entry = generator.run_suite(root, generator.Suite("architecture", "fixture", source.name, ""), 20)
            matrix = {"entries": [entry], "tested_count": 1, "scope": "component tests only"}
            (root / "COMPATIBILITY.json").write_text('{"cells":[{"verified":false}]}')
            (root / "COMPATIBILITY.md").write_text("# Existing Phase 1\n")
            generator.write_matrix(matrix, root)
            document = json.loads((root / "COMPATIBILITY.json").read_text())
            self.assertEqual(document["cells"], [{"verified": False}])
            generator.write_matrix(matrix, root)
            self.assertEqual((root / "COMPATIBILITY.md").read_text().count(generator.MARKER), 1)
            bad = {**matrix, "entries": [{**entry, "output": "fabricated output"}]}
            with self.assertRaisesRegex(ValueError, "output evidence"):
                generator.write_matrix(bad, root)

    def test_generated_real_matrix_advertises_only_passing_evidence(self):
        path = ROOT / "COMPATIBILITY.json"
        if not path.is_file() or "phase2" not in json.loads(path.read_text(encoding="utf-8")):
            self.skipTest("run scripts/build_phase2_compat_matrix.py to generate the matrix")
        matrix = json.loads(path.read_text(encoding="utf-8"))["phase2"]
        self.assertEqual(len([e for e in matrix["entries"] if e["kind"] == "quantization"]), 14)
        self.assertEqual({e["name"] for e in matrix["entries"] if e["kind"] == "architecture"},
                         set(generator.ARCHITECTURES))
        self.assertGreater(matrix["tested_count"], 0)
        self.assertEqual(generator.validate_matrix(matrix, ROOT), [])
        self.assertIn("not full-model inference", matrix["scope"])


def main() -> None:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Phase2CompatMatrixTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or result.skipped:
        raise SystemExit(1)
    print("ATLAS439_PHASE2_MATRIX_OK")


if __name__ == "__main__":
    main()
