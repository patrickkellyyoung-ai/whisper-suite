"""WHISP-296: SQLite queries return dict rows, and SQL errors are Err."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.sqlite_lib import Database, Err, Ok


def test_create_insert_and_parameterized_query(tmp_path: Path):
    opened = Database.open(str(tmp_path / "shop.db"))
    assert opened.ok is True
    db = opened.unwrap()
    created = db.execute("CREATE TABLE item (sku TEXT PRIMARY KEY, qty INTEGER NOT NULL)")
    assert created.ok is True
    assert db.execute("INSERT INTO item (sku, qty) VALUES (?, ?)", ("bolt", 4)).ok is True
    assert db.execute("INSERT INTO item (sku, qty) VALUES (?, ?)", ("nut", 9)).ok is True
    found = db.query("SELECT sku, qty FROM item WHERE qty > ? ORDER BY sku", (5,))
    assert found.ok is True
    assert found.unwrap() == [{"sku": "nut", "qty": 9}]
    assert all(isinstance(row["qty"], int) for row in found.unwrap())
    db.close()


def test_sql_errors_are_err_and_failed_transaction_rolls_back(tmp_path: Path):
    db = Database.open(str(tmp_path / "shop.db")).unwrap()
    db.execute("CREATE TABLE item (sku TEXT PRIMARY KEY, qty INTEGER)")
    db.execute("INSERT INTO item (sku, qty) VALUES (?, ?)", ("bolt", 1))
    broken = db.query("SELEKT sku FROM item")
    assert broken.ok is False
    assert broken.error.code == "SQLITE"
    assert broken.value is None

    def work(handle):
        wrote = handle.execute("INSERT INTO item (sku, qty) VALUES (?, ?)", ("nut", 2))
        assert wrote.ok is True
        return Err("CANCEL", "do not keep the nut")

    cancelled = db.transaction(work)
    assert cancelled.ok is False
    assert cancelled.error.code == "CANCEL"
    left = db.query("SELECT sku FROM item ORDER BY sku")
    assert left.unwrap() == [{"sku": "bolt"}]

    def keep(handle):
        handle.execute("INSERT INTO item (sku, qty) VALUES (?, ?)", ("washer", 3))
        return Ok("kept")

    kept = db.transaction(keep)
    assert kept.ok is True and kept.unwrap() == "kept"
    names = [row["sku"] for row in db.query("SELECT sku FROM item ORDER BY sku").unwrap()]
    assert names == ["bolt", "washer"]
    assert Database.open("").ok is False
    db.close()
