"""APEX-130: Test UI session & state recovery at ui/js/recovery.js.

The module is a real ES module, so the test executes it under node and drives
the actual persistence path: save -> storage -> parse -> checksum -> migrate ->
normalise -> restore. Corrupt, tampered, stale and future-version envelopes are
produced for real (including a hand-built v1 envelope), never mocked.

Run: python tests/test_apex_130_recovery.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECOVERY_JS = ROOT / "ui" / "js" / "recovery.js"

NODE_SCRIPT = r"""
import {
  SessionRecovery,
  MemoryStorage,
  checksum,
  stableStringify,
  normaliseState,
  RECOVERY_VERSION,
} from __RECOVERY_URL__;

function assert(cond, msg) {
  if (!cond) throw new Error(msg);
}

const T0 = 1_700_000_000_000;
let clock = T0;
const now = () => clock;

// ---- 1. round trip through storage, with hostile input normalised ----------
{
  const storage = new MemoryStorage();
  const rec = new SessionRecovery({ storage, now });
  const stored = rec.save({
    workspace: "  C:/work/demo  ",
    activeView: "not-a-view",
    openFiles: ["b.py", "a.py", "b.py", "", 42],
    activeFile: "missing.py",
    scroll: { "a.py": -12, "b.py": 340, "c.py": 99 },
    draft: "x".repeat(25_000),
    model: "  atlas-8b ",
  });
  assert(stored.version === RECOVERY_VERSION, "envelope version");
  assert(typeof stored.checksum === "string" && stored.checksum.length === 8, "checksum hex");

  const got = rec.restore();
  assert(got.ok === true, "restore should succeed");
  assert(got.state.workspace === "C:/work/demo", "workspace trimmed: " + got.state.workspace);
  assert(got.state.activeView === "chat", "unknown view falls back");
  assert(JSON.stringify(got.state.openFiles) === JSON.stringify(["b.py", "a.py"]), "dedupe: " + got.state.openFiles);
  assert(got.state.activeFile === "b.py", "active file falls back to first open");
  assert(got.state.scroll["a.py"] === 0, "negative scroll clamped");
  assert(got.state.scroll["b.py"] === 340, "scroll kept");
  assert(!("c.py" in got.state.scroll), "scroll for unopened file dropped");
  assert(got.state.draft.length === 20_000, "draft capped: " + got.state.draft.length);
  assert(got.state.model === "atlas-8b", "model trimmed");
  assert(got.stale === false && got.reasons.length === 0, "fresh session not stale");
  assert(got.ageMs === 0, "age uses injected clock");
  assert(rec.stats.saves === 1 && rec.stats.restores === 1, "stats tracked");
}

// ---- 2. corrupt payloads are refused, crash recovery still yields state ----
{
  const storage = new MemoryStorage({ "apex.ui.session": "{not json" });
  const rec = new SessionRecovery({ storage, now });
  const bad = rec.restore();
  assert(bad.ok === false && bad.reason === "corrupt_json", "corrupt json refused: " + JSON.stringify(bad));
  assert(bad.state.activeView === "chat" && bad.state.openFiles.length === 0, "defaults on refusal");
  assert(rec.stats.rejections === 1, "rejection counted");

  const fallback = rec.recoverAfterCrash();
  assert(fallback.source === "defaults", "crash with nothing restorable: " + fallback.source);
  assert(Array.isArray(fallback.reasons) && fallback.reasons[0] === "corrupt_json", "reason surfaced");

  // A single edited byte breaks the checksum: the tampered state is not restored.
  const good = new SessionRecovery({ storage: new MemoryStorage(), now });
  good.save({ openFiles: ["a.py"], activeFile: "a.py", draft: "hello" });
  const raw = JSON.parse(good.storage.getItem("apex.ui.session"));
  assert(raw.checksum === checksum(stableStringify({ version: raw.version, savedAt: raw.savedAt, state: raw.state })),
    "checksum reproducible");
  raw.state.draft = "tampered";
  good.storage.setItem("apex.ui.session", JSON.stringify(raw));
  const tampered = good.restore();
  assert(tampered.ok === false && tampered.reason === "checksum_mismatch", "tamper detected: " + tampered.reason);

  // In-memory last-good still wins for crash recovery after a later corruption.
  const rec2 = new SessionRecovery({ storage: new MemoryStorage(), now });
  rec2.save({ openFiles: ["keep.py"], activeFile: "keep.py" });
  rec2.storage.setItem("apex.ui.session", "garbage");
  const crashed = rec2.recoverAfterCrash();
  assert(crashed.source === "memory" && crashed.state.activeFile === "keep.py", "memory last-good survives");
}

// ---- 3. staleness, workspace mismatch, future version ----------------------
{
  const storage = new MemoryStorage();
  const rec = new SessionRecovery({ storage, now, ttlMs: 60_000 });
  rec.save({ workspace: "ws-a", openFiles: ["a.py"], activeFile: "a.py" });

  clock = T0 + 60_001;
  const expired = rec.restore();
  assert(expired.ok && expired.stale === true, "old session flagged");
  assert(expired.reasons.includes("expired"), "expired reason: " + expired.reasons);
  assert(expired.ageMs === 60_001, "age measured from savedAt");

  clock = T0 + 1_000;
  const wrongWs = rec.restore({ workspace: "ws-b" });
  assert(wrongWs.stale === true && wrongWs.reasons.includes("workspace_mismatch"), "workspace mismatch");

  const sameWs = rec.restore({ workspace: "ws-a" });
  assert(sameWs.stale === false, "matching workspace is fresh");

  const future = { version: RECOVERY_VERSION + 1, savedAt: clock, state: {} };
  future.checksum = checksum(stableStringify({ version: future.version, savedAt: future.savedAt, state: future.state }));
  rec.storage.setItem("apex.ui.session", JSON.stringify(future));
  const refused = rec.restore();
  assert(refused.ok === false && refused.reason === "future_version", "future version refused: " + refused.reason);
}

// ---- 4. v1 envelopes migrate forward --------------------------------------
{
  const storage = new MemoryStorage();
  const rec = new SessionRecovery({ storage, now });
  const v1state = { workspace: "ws", activeView: "editor", tabs: ["one.py", "two.py"], draft: "d", model: "m" };
  const body = { version: 1, savedAt: T0, state: v1state };
  storage.setItem("apex.ui.session", JSON.stringify({ ...body, checksum: checksum(stableStringify(body)) }));

  const got = rec.restore();
  assert(got.ok === true && got.migratedFrom === 1, "migrated from v1: " + JSON.stringify(got.migratedFrom));
  assert(JSON.stringify(got.state.openFiles) === JSON.stringify(["one.py", "two.py"]), "tabs became openFiles");
  assert(got.state.activeFile === "one.py", "activeFile derived");
  assert(got.state.activeView === "editor", "known view kept");
  assert(!("tabs" in got.state), "legacy field dropped");
}

// ---- 5. history ring + rollback + listeners -------------------------------
{
  const storage = new MemoryStorage();
  const rec = new SessionRecovery({ storage, now, maxHistory: 3 });
  const events = [];
  const off = rec.subscribe((event, payload) => events.push([event, Boolean(payload)]));

  rec.save({ activeView: "chat", openFiles: ["a.py"], activeFile: "a.py", draft: "first" });
  rec.save({ activeView: "editor", openFiles: ["a.py", "b.py"], activeFile: "b.py", draft: "second" });
  rec.save({ activeView: "terminal", openFiles: ["c.py"], activeFile: "c.py", draft: "third" });

  const snaps = rec.snapshots();
  assert(snaps.length === 2, "history keeps previous envelopes: " + snaps.length);
  assert(snaps[0].state.draft === "second", "newest snapshot first: " + snaps[0].state.draft);
  assert(snaps[1].state.draft === "first", "older snapshot second");

  const rolled = rec.rollback(1);
  assert(rolled.ok === true && rolled.state.draft === "first", "rollback to oldest snapshot");
  assert(rec.restore().state.activeView === "chat", "rollback persisted the restored state");
  assert(rec.rollback(99).ok === false, "out of range rollback refused");

  assert(events.some(([e]) => e === "save"), "save events emitted");
  assert(events.some(([e]) => e === "rollback"), "rollback event emitted");
  assert(events.every(([, hasPayload]) => hasPayload === true), "listeners receive real payloads");
  off();
  rec.save({ draft: "after unsubscribe" });
  const count = events.length;
  rec.save({ draft: "again" });
  assert(events.length === count, "unsubscribe stops delivery");
}

// ---- 6. normaliser and describe() ----------------------------------------
{
  const n = normaliseState({ openFiles: "nope", scroll: [], activeView: "editor", draft: 7 });
  assert(n.activeView === "editor" && n.openFiles.length === 0 && n.draft === "", "garbage normalised");

  const rec = new SessionRecovery({ storage: new MemoryStorage(), now });
  assert(rec.describe().startsWith("no restorable session"), "describe empty: " + rec.describe());
  rec.save({ openFiles: ["a.py", "b.py"], activeFile: "a.py" });
  const line = rec.describe();
  assert(line.includes("2 file(s)") && !line.includes("1970-01-01"), "describe summary: " + line);
}

console.log("APEX130_RECOVERY_OK");
"""


def test_recovery_module_exports() -> None:
    source = RECOVERY_JS.read_text(encoding="utf-8")
    for symbol in ("export class SessionRecovery", "export class MemoryStorage",
                   "export function normaliseState", "export function migrateEnvelope",
                   "export function checksum", "export const RECOVERY_VERSION"):
        assert symbol in source, f"missing {symbol}"
    assert "window." not in source and "localStorage.getItem(" not in source, \
        "module must not depend on browser globals"


def test_session_recovery_under_node() -> None:
    if not RECOVERY_JS.exists():
        raise SystemExit(f"missing deliverable {RECOVERY_JS}")
    script = NODE_SCRIPT.replace("__RECOVERY_URL__", repr(RECOVERY_JS.as_uri()))
    result = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
    )
    print(result.stdout, end="")
    assert result.returncode == 0, result.stderr
    assert "APEX130_RECOVERY_OK" in result.stdout


def main() -> int:
    test_recovery_module_exports()
    test_session_recovery_under_node()
    print("APEX-130 PASS: session save/restore, checksum tamper rejection, v1 migration, "
          "staleness flags, history rollback and normalisation verified under node")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
