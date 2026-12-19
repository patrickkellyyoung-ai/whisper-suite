"""Built-in filesystem MCP server adapter with a self-test.

Exposes a root-confined filesystem as MCP tools (`fs_list`, `fs_read`, `fs_write`)
with MCP-shaped `tools/list` and `tools/call` handlers. Every path is resolved
against the root and rejected if it escapes it, including via `..` segments,
absolute paths, and symlinks that point outside the root.

Run `python -I test_fs_mcp.py` to execute the self-test (unittest suite).

Deliverable: whisper_apex/apex/mcp_client/test_fs_mcp.py
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest
from typing import Any

MAX_READ_BYTES = 1024 * 1024

TOOLS = [
    {
        "name": "fs_list",
        "description": "List entries in a directory under the root.",
        "inputSchema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
    {
        "name": "fs_read",
        "description": "Read a UTF-8 text file under the root (max 1 MiB).",
        "inputSchema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
    {
        "name": "fs_write",
        "description": "Write UTF-8 text to a file under the root, creating parents.",
        "inputSchema": {
            "type": "object",
            "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"],
        },
    },
]


class PathEscapeError(ValueError):
    """Requested path resolves outside the configured root."""


class FilesystemAdapter:
    def __init__(self, root: str):
        if not os.path.isdir(root):
            raise ValueError(f"root is not a directory: {root}")
        self.root = os.path.realpath(root)

    def resolve(self, rel: str) -> str:
        if not isinstance(rel, str) or not rel:
            raise ValueError("path must be a non-empty string")
        if os.path.isabs(rel) or rel.startswith(("/", "\\")):
            raise PathEscapeError("absolute paths are not allowed")
        candidate = os.path.realpath(os.path.join(self.root, rel))
        if os.path.commonpath([candidate, self.root]) != self.root:
            raise PathEscapeError(f"path escapes root: {rel}")
        return candidate

    def list_dir(self, rel: str) -> list[dict]:
        target = self.resolve(rel)
        if not os.path.isdir(target):
            raise NotADirectoryError(rel)
        out = []
        for name in sorted(os.listdir(target)):
            full = os.path.join(target, name)
            out.append({"name": name, "type": "dir" if os.path.isdir(full) else "file"})
        return out

    def read_text(self, rel: str) -> str:
        target = self.resolve(rel)
        if not os.path.isfile(target):
            raise FileNotFoundError(rel)
        if os.path.getsize(target) > MAX_READ_BYTES:
            raise ValueError("file exceeds 1 MiB read limit")
        with open(target, "rb") as fh:
            return fh.read().decode("utf-8")

    def write_text(self, rel: str, content: str) -> int:
        target = self.resolve(rel)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        data = content.encode("utf-8")
        with open(target, "wb") as fh:
            fh.write(data)
        return len(data)

    # ---- MCP surface -------------------------------------------------------
    def tools_list(self) -> dict:
        return {"tools": TOOLS}

    def tools_call(self, name: str, arguments: dict) -> dict:
        args = arguments or {}
        try:
            if name == "fs_list":
                payload: Any = self.list_dir(args["path"])
            elif name == "fs_read":
                payload = self.read_text(args["path"])
            elif name == "fs_write":
                payload = {"bytes_written": self.write_text(args["path"], args["content"])}
            else:
                return _tool_error(f"unknown tool: {name}")
        except PathEscapeError as exc:
            return _tool_error(str(exc))
        except (KeyError, ValueError, OSError, UnicodeDecodeError) as exc:
            return _tool_error(f"{type(exc).__name__}: {exc}")
        text = payload if isinstance(payload, str) else json.dumps(payload)
        return {"content": [{"type": "text", "text": text}], "isError": False}


def _tool_error(message: str) -> dict:
    return {"content": [{"type": "text", "text": message}], "isError": True}


class FsMcpTests(unittest.TestCase):
    def setUp(self):
        self.base = tempfile.mkdtemp(prefix="fs_mcp_")
        self.root = os.path.join(self.base, "root")
        os.makedirs(self.root)
        self.outside = os.path.join(self.base, "outside.txt")
        with open(self.outside, "w", encoding="utf-8") as fh:
            fh.write("secret")
        self.fs = FilesystemAdapter(self.root)

    def tearDown(self):
        shutil.rmtree(self.base, ignore_errors=True)

    def test_tools_list_names_three_tools(self):
        names = [t["name"] for t in self.fs.tools_list()["tools"]]
        self.assertEqual(names, ["fs_list", "fs_read", "fs_write"])

    def test_write_then_read_round_trip_unicode(self):
        res = self.fs.tools_call("fs_write", {"path": "a/b.txt", "content": "héllo ✓"})
        self.assertFalse(res["isError"])
        res = self.fs.tools_call("fs_read", {"path": "a/b.txt"})
        self.assertEqual(res["content"][0]["text"], "héllo ✓")

    def test_list_reports_files_and_dirs_sorted(self):
        self.fs.write_text("z.txt", "1")
        os.makedirs(os.path.join(self.root, "adir"))
        res = self.fs.tools_call("fs_list", {"path": "."})
        entries = json.loads(res["content"][0]["text"])
        self.assertEqual(entries, [{"name": "adir", "type": "dir"}, {"name": "z.txt", "type": "file"}])

    def test_dotdot_escape_rejected(self):
        res = self.fs.tools_call("fs_read", {"path": "../outside.txt"})
        self.assertTrue(res["isError"])
        self.assertIn("escapes root", res["content"][0]["text"])

    def test_absolute_path_rejected(self):
        res = self.fs.tools_call("fs_read", {"path": self.outside})
        self.assertTrue(res["isError"])

    def test_symlink_escape_rejected(self):
        link = os.path.join(self.root, "link.txt")
        try:
            os.symlink(self.outside, link)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks not permitted on this host")
        res = self.fs.tools_call("fs_read", {"path": "link.txt"})
        self.assertTrue(res["isError"])

    def test_missing_file_is_tool_error_not_exception(self):
        res = self.fs.tools_call("fs_read", {"path": "nope.txt"})
        self.assertTrue(res["isError"])

    def test_oversize_read_rejected(self):
        self.fs.write_text("big.txt", "x" * (MAX_READ_BYTES + 1))
        res = self.fs.tools_call("fs_read", {"path": "big.txt"})
        self.assertTrue(res["isError"])
        self.assertIn("1 MiB", res["content"][0]["text"])

    def test_unknown_tool_is_error(self):
        res = self.fs.tools_call("fs_delete", {"path": "x"})
        self.assertTrue(res["isError"])

    def test_missing_argument_is_error(self):
        res = self.fs.tools_call("fs_write", {"path": "x.txt"})
        self.assertTrue(res["isError"])

    def test_root_must_be_directory(self):
        with self.assertRaises(ValueError):
            FilesystemAdapter(os.path.join(self.base, "missing"))


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(FsMcpTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful():
        print("FS_MCP_SELFTEST: PASS")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
