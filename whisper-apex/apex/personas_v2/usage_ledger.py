"""Per-persona latency & token usage attribution ledger for Whisper APEX v2.0 Studio.

Every model call made on behalf of a persona is recorded in a local WAL-mode
SQLite ledger: prompt/completion tokens, total latency, time-to-first-token,
model name, turn/session ids and optional metadata. Summaries expose per-persona
totals, averages, p50/p95 latency, throughput and recent history.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import math
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

TOKEN = "APEX2-020_OK"

SCHEMA_VERSION = 1


class UsageLedgerError(ValueError):
    """Raised for invalid usage-ledger input."""


def estimate_tokens(text: str) -> int:
    """Cheap dependency-free token estimate (~4 chars per token, word aware)."""
    if not text:
        return 0
    words = text.split()
    by_chars = math.ceil(len(text) / 4)
    return max(1, by_chars if by_chars >= len(words) else len(words))


def _percentile(sorted_values: List[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    rank = (len(sorted_values) - 1) * (pct / 100.0)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return float(sorted_values[lo])
    frac = rank - lo
    return float(sorted_values[lo] * (1 - frac) + sorted_values[hi] * frac)


class UsageLedger:
    """SQLite-backed attribution ledger for persona model usage."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=15000")
        return conn

    def _init_schema(self) -> None:
        conn = self._connect()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    applied_at REAL NOT NULL
                )
                """
            )
            row = conn.execute("SELECT MAX(version) AS v FROM schema_migrations").fetchone()
            current = int(row["v"]) if row and row["v"] is not None else 0
            if current < 1:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS usage_events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        persona_id TEXT NOT NULL,
                        model TEXT NOT NULL DEFAULT '',
                        turn_id TEXT,
                        session_id TEXT,
                        prompt_tokens INTEGER NOT NULL,
                        completion_tokens INTEGER NOT NULL,
                        latency_ms REAL NOT NULL,
                        first_token_ms REAL,
                        tokens_per_sec REAL,
                        ok INTEGER NOT NULL DEFAULT 1,
                        error TEXT,
                        metadata_json TEXT NOT NULL DEFAULT '{}',
                        created_at REAL NOT NULL
                    )
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_usage_persona ON usage_events(persona_id)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_usage_session ON usage_events(session_id)"
                )
                conn.execute(
                    "INSERT INTO schema_migrations(version, applied_at) VALUES (1, ?)",
                    (time.time(),),
                )
            conn.commit()
        finally:
            conn.close()

    def schema_version(self) -> int:
        conn = self._connect()
        try:
            row = conn.execute("SELECT MAX(version) AS v FROM schema_migrations").fetchone()
            return int(row["v"]) if row and row["v"] is not None else 0
        finally:
            conn.close()

    # ---- recording ------------------------------------------------------
    def record(
        self,
        persona_id: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_ms: float,
        first_token_ms: Optional[float] = None,
        model: Optional[str] = None,
        turn_id: Optional[str] = None,
        session_id: Optional[str] = None,
        ok: bool = True,
        error: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        created_at: Optional[float] = None,
    ) -> Dict[str, Any]:
        pid = str(persona_id or "").strip()
        if not pid:
            raise UsageLedgerError("persona_id must be non-empty")
        pt = int(prompt_tokens)
        ct = int(completion_tokens)
        if pt < 0 or ct < 0:
            raise UsageLedgerError("token counts must be >= 0")
        lat = float(latency_ms)
        if lat < 0:
            raise UsageLedgerError("latency_ms must be >= 0")
        ttft = None
        if first_token_ms is not None:
            ttft = float(first_token_ms)
            if ttft < 0 or ttft > lat:
                raise UsageLedgerError("first_token_ms must be between 0 and latency_ms")
        tps = (ct / (lat / 1000.0)) if lat > 0 and ct > 0 else 0.0
        ts = float(created_at if created_at is not None else time.time())
        conn = self._connect()
        try:
            cur = conn.execute(
                """
                INSERT INTO usage_events(
                    persona_id, model, turn_id, session_id,
                    prompt_tokens, completion_tokens, latency_ms, first_token_ms,
                    tokens_per_sec, ok, error, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pid,
                    str(model or ""),
                    turn_id,
                    session_id,
                    pt,
                    ct,
                    lat,
                    ttft,
                    tps,
                    1 if ok else 0,
                    error,
                    json.dumps(metadata or {}),
                    ts,
                ),
            )
            conn.commit()
            event_id = int(cur.lastrowid)
        finally:
            conn.close()
        return self.get(event_id)

    def record_from_text(
        self,
        persona_id: str,
        prompt_text: str,
        completion_text: str,
        latency_ms: float,
        first_token_ms: Optional[float] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        return self.record(
            persona_id,
            estimate_tokens(prompt_text or ""),
            estimate_tokens(completion_text or ""),
            latency_ms,
            first_token_ms=first_token_ms,
            **kwargs,
        )

    @contextmanager
    def timed(
        self,
        persona_id: str,
        model: Optional[str] = None,
        turn_id: Optional[str] = None,
        session_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Iterator[Dict[str, Any]]:
        """Context manager that times a call; caller fills token counts."""
        state: Dict[str, Any] = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "first_token_ms": None,
            "ok": True,
            "error": None,
        }
        started = time.perf_counter()
        try:
            yield state
        except Exception as exc:
            state["ok"] = False
            state["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            self.record(
                persona_id,
                state.get("prompt_tokens", 0),
                state.get("completion_tokens", 0),
                elapsed_ms,
                first_token_ms=state.get("first_token_ms"),
                model=model,
                turn_id=turn_id,
                session_id=session_id,
                ok=bool(state.get("ok", True)),
                error=state.get("error"),
                metadata=metadata,
            )

    # ---- lookups --------------------------------------------------------
    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "id": int(row["id"]),
            "persona_id": row["persona_id"],
            "model": row["model"],
            "turn_id": row["turn_id"],
            "session_id": row["session_id"],
            "prompt_tokens": int(row["prompt_tokens"]),
            "completion_tokens": int(row["completion_tokens"]),
            "total_tokens": int(row["prompt_tokens"]) + int(row["completion_tokens"]),
            "latency_ms": float(row["latency_ms"]),
            "first_token_ms": row["first_token_ms"],
            "tokens_per_sec": float(row["tokens_per_sec"] or 0.0),
            "ok": bool(row["ok"]),
            "error": row["error"],
            "metadata": json.loads(row["metadata_json"] or "{}"),
            "created_at": float(row["created_at"]),
        }

    def get(self, event_id: int) -> Dict[str, Any]:
        conn = self._connect()
        try:
            row = conn.execute("SELECT * FROM usage_events WHERE id = ?", (int(event_id),)).fetchone()
            if row is None:
                raise UsageLedgerError(f"usage event {event_id} not found")
            return self._row_to_dict(row)
        finally:
            conn.close()

    def recent(
        self,
        persona_id: Optional[str] = None,
        session_id: Optional[str] = None,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        if limit < 1:
            raise UsageLedgerError("limit must be >= 1")
        clauses: List[str] = []
        params: List[Any] = []
        if persona_id is not None:
            clauses.append("persona_id = ?")
            params.append(str(persona_id))
        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(str(session_id))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(int(limit))
        conn = self._connect()
        try:
            rows = conn.execute(
                f"SELECT * FROM usage_events {where} ORDER BY id DESC LIMIT ?", params
            ).fetchall()
            return [self._row_to_dict(r) for r in rows]
        finally:
            conn.close()

    # ---- aggregation ----------------------------------------------------
    def _aggregate(self, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        requests = len(rows)
        prompt = sum(r["prompt_tokens"] for r in rows)
        completion = sum(r["completion_tokens"] for r in rows)
        latencies = sorted(r["latency_ms"] for r in rows)
        ttfts = sorted(
            float(r["first_token_ms"]) for r in rows if r["first_token_ms"] is not None
        )
        total_latency = sum(latencies)
        failures = sum(1 for r in rows if not r["ok"])
        models: Dict[str, int] = {}
        for r in rows:
            if r["model"]:
                models[r["model"]] = models.get(r["model"], 0) + 1
        return {
            "requests": requests,
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
            "failures": failures,
            "total_latency_ms": round(total_latency, 3),
            "avg_latency_ms": round(total_latency / requests, 3) if requests else 0.0,
            "p50_latency_ms": round(_percentile(latencies, 50), 3),
            "p95_latency_ms": round(_percentile(latencies, 95), 3),
            "avg_ttft_ms": round(sum(ttfts) / len(ttfts), 3) if ttfts else None,
            "tokens_per_sec": round(
                (completion / (total_latency / 1000.0)) if total_latency > 0 and completion else 0.0,
                3,
            ),
            "models": models,
        }

    def persona_summary(
        self, persona_id: str, session_id: Optional[str] = None, since: Optional[float] = None
    ) -> Dict[str, Any]:
        pid = str(persona_id or "").strip()
        if not pid:
            raise UsageLedgerError("persona_id must be non-empty")
        clauses = ["persona_id = ?"]
        params: List[Any] = [pid]
        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(str(session_id))
        if since is not None:
            clauses.append("created_at >= ?")
            params.append(float(since))
        conn = self._connect()
        try:
            rows = [
                self._row_to_dict(r)
                for r in conn.execute(
                    f"SELECT * FROM usage_events WHERE {' AND '.join(clauses)} ORDER BY id",
                    params,
                ).fetchall()
            ]
        finally:
            conn.close()
        summary = self._aggregate(rows)
        summary["persona_id"] = pid
        if session_id is not None:
            summary["session_id"] = str(session_id)
        return summary

    def session_summary(self, session_id: str) -> Dict[str, Any]:
        sid = str(session_id or "").strip()
        if not sid:
            raise UsageLedgerError("session_id must be non-empty")
        conn = self._connect()
        try:
            rows = [
                self._row_to_dict(r)
                for r in conn.execute(
                    "SELECT * FROM usage_events WHERE session_id = ? ORDER BY id", (sid,)
                ).fetchall()
            ]
        finally:
            conn.close()
        summary = self._aggregate(rows)
        summary["session_id"] = sid
        return summary

    def attribution_report(self, session_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Per-persona attribution rows sorted by total tokens, then requests."""
        clauses: List[str] = []
        params: List[Any] = []
        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(str(session_id))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        conn = self._connect()
        try:
            persona_ids = [
                r["persona_id"]
                for r in conn.execute(
                    f"SELECT DISTINCT persona_id FROM usage_events {where}", params
                ).fetchall()
            ]
        finally:
            conn.close()
        report = [self.persona_summary(pid, session_id=session_id) for pid in persona_ids]
        report.sort(key=lambda s: (-s["total_tokens"], -s["requests"], s["persona_id"]))
        return report

    def totals(self, session_id: Optional[str] = None) -> Dict[str, Any]:
        clauses: List[str] = []
        params: List[Any] = []
        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(str(session_id))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        conn = self._connect()
        try:
            rows = [
                self._row_to_dict(r)
                for r in conn.execute(
                    f"SELECT * FROM usage_events {where} ORDER BY id", params
                ).fetchall()
            ]
        finally:
            conn.close()
        summary = self._aggregate(rows)
        summary["personas"] = len({r["persona_id"] for r in rows})
        return summary

    def turn_breakdown(self, turn_id: str) -> List[Dict[str, Any]]:
        tid = str(turn_id or "").strip()
        if not tid:
            raise UsageLedgerError("turn_id must be non-empty")
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM usage_events WHERE turn_id = ? ORDER BY id", (tid,)
            ).fetchall()
            return [self._row_to_dict(r) for r in rows]
        finally:
            conn.close()

    def delete_persona(self, persona_id: str) -> int:
        pid = str(persona_id or "").strip()
        if not pid:
            raise UsageLedgerError("persona_id must be non-empty")
        conn = self._connect()
        try:
            cur = conn.execute("DELETE FROM usage_events WHERE persona_id = ?", (pid,))
            conn.commit()
            return int(cur.rowcount)
        finally:
            conn.close()

    def export_json(self, session_id: Optional[str] = None) -> str:
        clauses: List[str] = []
        params: List[Any] = []
        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(str(session_id))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        conn = self._connect()
        try:
            rows = [
                self._row_to_dict(r)
                for r in conn.execute(
                    f"SELECT * FROM usage_events {where} ORDER BY id", params
                ).fetchall()
            ]
        finally:
            conn.close()
        return json.dumps(
            {"schema_version": SCHEMA_VERSION, "events": rows,
             "totals": self.totals(session_id=session_id)},
            indent=2,
        )


def main() -> int:
    import tempfile

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        ledger = UsageLedger(Path(tmp) / "usage.db")
        assert ledger.schema_version() == SCHEMA_VERSION

        e1 = ledger.record("ada", 120, 80, 2000.0, first_token_ms=250.0,
                           model="qwen-9b", turn_id="t1", session_id="s1")
        assert e1["total_tokens"] == 200 and e1["ok"]
        assert ledger.record("ada", 100, 50, 1000.0, first_token_ms=100.0,
                             model="qwen-9b", turn_id="t1", session_id="s1")["completion_tokens"] == 50
        ledger.record("rex", 60, 40, 800.0, first_token_ms=120.0,
                      model="qwen-4b", turn_id="t2", session_id="s1")
        ledger.record_from_text("tess", "Review this patch", "Looks good to me",
                                latency_ms=300.0, turn_id="t3")

        ada = ledger.persona_summary("ada")
        assert ada["requests"] == 2
        assert ada["prompt_tokens"] == 220 and ada["completion_tokens"] == 130
        assert ada["p50_latency_ms"] == 1500.0
        assert ada["avg_ttft_ms"] == 175.0
        assert ada["models"] == {"qwen-9b": 2}

        report = ledger.attribution_report()
        assert len(report) == 3
        assert report[0]["total_tokens"] == 350
        assert report[0]["persona_id"] == "ada"

        session = ledger.session_summary("s1")
        assert session["requests"] == 3
        assert len(ledger.turn_breakdown("t1")) == 2
        assert len(ledger.recent(persona_id="ada")) == 2
        assert ledger.totals()["personas"] == 3

        with ledger.timed("mira", model="qwen-4b", session_id="s2") as call:
            call["prompt_tokens"] = 10
            call["completion_tokens"] = 5
        mira = ledger.persona_summary("mira")
        assert mira["requests"] == 1 and mira["total_tokens"] == 15

        try:
            with ledger.timed("mira", session_id="s2"):
                raise RuntimeError("upstream 500")
        except RuntimeError:
            pass
        failed = ledger.recent(persona_id="mira")[0]
        assert not failed["ok"] and "upstream 500" in failed["error"]

        data = json.loads(ledger.export_json(session_id="s1"))
        assert len(data["events"]) == 3
        assert ledger.delete_persona("ada") == 2
        assert ledger.persona_summary("ada")["requests"] == 0

    print(TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
