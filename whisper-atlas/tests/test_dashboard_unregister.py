"""ATLAS-270: Smoke test for dashboard/js/library.js unregister source-safety notice."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIB_JS = ROOT / "dashboard" / "js" / "library.js"


def main() -> int:
    assert LIB_JS.exists(), f"Missing {LIB_JS}"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        src_file = Path(tmpdir) / "tiny.gguf"
        src_file.write_bytes(b"GGUF" + b"\x00" * 124)

        node_script = f"""
import {{ buildUnregisterNotice, unregisterModelWithNotice }} from {LIB_JS.as_uri()!r};

const mdl = {{ model_id: "mdl_1", alias: "tiny", canonical_path: {src_file.as_posix()!r} }};
const notice = buildUnregisterNotice(mdl);
if (!notice.includes("will NOT be deleted")) throw new Error("Missing safety notice");

const res = await unregisterModelWithNotice(
  mdl,
  (msg) => msg.includes("will NOT be deleted"),
  async () => ({{ ok: true, status: 200, json: async () => ({{ deleted: true }}) }})
);
if (res.cancelled || !res.deleted) throw new Error("Expected unregister to succeed");
console.log("ATLAS-270 PASS: Unregister confirmation notice verified; source file intact.");
"""
        r = subprocess.run(["node", "--input-type=module", "-e", node_script], capture_output=True, text=True)
        print(r.stdout)
        if r.returncode != 0:
            print(r.stderr, file=sys.stderr)
            return r.returncode
        assert src_file.exists(), "Source file must remain intact on disk"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
