"""Real-file immutable handoffs, persistence and recipient isolation (APEX-087)."""
import base64
import hashlib
import json
import sqlite3
import subprocess
import sys
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.planning.artifacts import ArtifactError, ArtifactRegistry
from apex.tools.fs_read import ReadError


@pytest.mark.parametrize("kind", ["patch", "log", "screenshot", "test_report"])
def test_receiving_agent_retrieves_exact_content_hash(tmp_path, kind):
    run = subprocess.run([sys.executable, "-c", "print(sum(range(10)))"],
                         capture_output=True, check=True)
    payloads = {
        "patch": b"--- a/file.py\n+++ b/file.py\n@@ -1 +1 @@\n-print(1)\n+print(2)\n",
        "log": run.stdout,
        "test_report": json.dumps({"returncode": run.returncode,
                                  "stdout": run.stdout.decode()}).encode(),
        "screenshot": base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRZkAAAAASUVORK5CYII="
        ),
    }
    path = tmp_path / "artifact.bin"
    path.write_bytes(payloads[kind])
    with ArtifactRegistry(tmp_path / "registry.db", tmp_path) as registry:
        reference = registry.register(path, owner="Carol", task_id="task-1", kind=kind)
        assert registry.handoff(reference.id, sender="Carol", recipient="Receiver") == reference
        result = registry.receive(reference.id, agent="Receiver", expected_sha256=reference.sha256)
        assert result.content == payloads[kind]
        assert result.reference.sha256 == hashlib.sha256(result.content).hexdigest()
        assert result.reference.size == len(result.content)
        with pytest.raises(FrozenInstanceError):
            result.reference.sha256 = "changed"


def test_source_edits_deletion_and_restart_preserve_registered_version(tmp_path):
    path = tmp_path / "patch.diff"
    original = b"--- a/a\n+++ b/a\n@@ -1 +1 @@\n-old\n+new\n"
    path.write_bytes(original)
    db = tmp_path / "registry.db"
    with ArtifactRegistry(db, tmp_path) as registry:
        reference = registry.register(path, owner="Carol", task_id="task-1", kind="patch",
                                      recipients=["Receiver"])
    path.write_bytes(b"unrelated later version")
    path.unlink()
    with ArtifactRegistry(db, tmp_path) as registry:
        assert registry.receive(reference.id, agent="Receiver").content == original
        assert registry.list_for("Receiver", task_id="task-1") == (reference,)
        assert registry.list_for("Receiver", task_id="other-task") == ()
        assert registry.list_for("Unrelated") == ()


def test_unauthorized_handoffs_and_reads_fail_before_payload_access(tmp_path):
    path = tmp_path / "log.txt"
    path.write_bytes(b"real execution output\n")
    with ArtifactRegistry(tmp_path / "registry.db", tmp_path) as registry:
        reference = registry.register(path, owner="Carol", task_id="task", kind="log")
        for operation in (lambda: registry.receive(reference.id, agent="Unrelated"),
                          lambda: registry.get_ref(reference.id, agent="Unrelated"),
                          lambda: registry.handoff(reference.id, sender="Unrelated", recipient="Receiver")):
            with pytest.raises(ArtifactError) as error:
                operation()
            assert error.value.code == "FORBIDDEN"
        registry.handoff(reference.id, sender="Carol", recipient="Receiver")
        registry.handoff(reference.id, sender="Receiver", recipient="Next")
        assert registry.receive(reference.id, agent="Next").content == path.read_bytes()
        with pytest.raises(ArtifactError, match="expected content hash"):
            registry.receive(reference.id, agent="Next", expected_sha256="0" * 64)


def test_tampered_store_is_not_returned_or_reused(tmp_path):
    path = tmp_path / "report.json"
    path.write_bytes(b'{"passed": 1, "failed": 0}')
    db = tmp_path / "registry.db"
    with ArtifactRegistry(db, tmp_path) as registry:
        reference = registry.register(path, owner="Carol", task_id="task", kind="test_report")
        with sqlite3.connect(db) as connection:
            connection.execute("UPDATE artifact_blobs SET data=?", (b"tampered",))
        with pytest.raises(ArtifactError) as error:
            registry.receive(reference.id, agent="Carol")
        assert error.value.code == "INTEGRITY"
        with pytest.raises(ArtifactError, match="corrupted"):
            registry.register(path, owner="Carol", task_id="other", kind="test_report")
        assert len(registry.list_for("Carol")) == 1


def test_workspace_escape_and_size_limit_are_rejected(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"outside scope")
    oversized = work / "large.txt"
    oversized.write_bytes(b"12345")
    with ArtifactRegistry(work / "registry.db", work, max_artifact_bytes=4) as registry:
        for path in (outside, Path(r"..\outside.txt"), oversized):
            with pytest.raises(ReadError):
                registry.register(path, owner="Carol", task_id="task", kind="log")
        assert registry.list_for("Carol") == ()
        with pytest.raises(ArtifactError, match="recipients"):
            registry.register(oversized, owner="Carol", task_id="task", kind="log", recipients="Receiver")


def main() -> int:
    result = pytest.main([__file__, "-q"])
    if result == 0:
        print("APEX_087_TESTS_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
