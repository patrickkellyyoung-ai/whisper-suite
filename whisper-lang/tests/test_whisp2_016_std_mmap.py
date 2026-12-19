"""Verify zero-copy range boundaries and native Whisper std.io imports."""
import json
import mmap
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from whisper_lang.stdlib.registry import DEFAULT_STDLIB
from whisper_lang.v2_ai.std_mmap import mmap_slice
from whisper_lang.vm.full_runtime import run_whisper_program


class MappedFileTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.path = Path(scratch.name) / "data.bin"
        self.granularity = mmap.ALLOCATIONGRANULARITY
        self.path.write_bytes(b"x" * (self.granularity - 2) + b"ABCDEFGHIJ")

    def test_unaligned_range_crosses_mapping_boundary_without_copy(self):
        with mmap_slice(self.path, self.granularity - 1, 5).unwrap() as mapped:
            with mapped.view() as whole, mapped.view(1, 3) as middle:
                self.assertIsInstance(whole.obj, mmap.mmap)
                self.assertIs(whole.obj, middle.obj)
                self.assertTrue(middle.readonly)
                self.assertEqual(bytes(whole), b"BCDEF")
                self.assertEqual(bytes(middle), b"CDE")
                with self.assertRaises(TypeError):
                    middle[0] = 0
        with self.assertRaisesRegex(ValueError, "closed"):
            mapped.view()

    def test_close_rejects_live_export_until_the_caller_releases_it(self):
        mapped = mmap_slice(self.path, 0, 1).unwrap()
        borrowed = mapped.view()
        try:
            with self.assertRaises(BufferError):
                mapped.close()
            self.assertEqual(borrowed[0], ord("x"))
        finally:
            borrowed.release()
            mapped.close()
        self.path.unlink()
        self.assertFalse(self.path.exists())

    def test_empty_and_invalid_ranges_and_missing_files(self):
        size = self.path.stat().st_size
        with mmap_slice(self.path, size).unwrap() as mapped, mapped.view() as empty:
            self.assertEqual(len(empty), 0)
        with mmap_slice(self.path, size - 2).unwrap() as mapped, mapped.view() as tail:
            self.assertEqual(bytes(tail), b"IJ")
        for offset, length in ((-1, 1), (size + 1, 0), (size - 1, 2), (0, -1), (True, 1)):
            self.assertEqual(mmap_slice(self.path, offset, length).error.code, "EINVAL")
        nowhere = self.path.with_name("absent.bin")
        self.assertEqual(mmap_slice(nowhere).error.code, "ENOENT")
        nowhere.touch()
        with mmap_slice(nowhere).unwrap() as mapped, mapped.view() as empty:
            self.assertEqual(len(empty), 0)

    def test_whisper_program_reads_requested_byte_via_std_io(self):
        self.assertIs(DEFAULT_STDLIB.exports("io")["mmap_slice"], mmap_slice)
        path = json.dumps(self.path.as_posix())
        _, _, env = run_whisper_program(
            "import std.io as mio\n"
            f"let mapped = mio.mmap_slice({path}, {self.granularity}, 2).unwrap()\n"
            "let observed = mapped.byte_at(1)\n"
            "mapped.close()\n",
            call_main=False,
        )
        self.assertEqual(env["observed"], ord("D"))
