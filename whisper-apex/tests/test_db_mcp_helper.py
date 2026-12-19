"""Tests for APEX2-052-R2 SQLite/Postgres read-only MCP bridge helper."""
import os
import sqlite3
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from apex.mcp_client.db_mcp_helper import (
    ReadOnlyDbMcpBridge,
    ReadOnlyViolationError,
    validate_readonly_sql,
)


class TestDbMcpHelper(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.tmp.close()
        conn = sqlite3.connect(self.tmp.name)
        conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT, qty INTEGER)")
        conn.execute("INSERT INTO items (name, qty) VALUES ('potion', 5), ('sword', 1)")
        conn.commit()
        conn.close()
        self.bridge = ReadOnlyDbMcpBridge(self.tmp.name)

    def tearDown(self) -> None:
        if os.path.exists(self.tmp.name):
            os.unlink(self.tmp.name)

    def test_list_describe_and_query(self) -> None:
        tools = [t["name"] for t in self.bridge.list_tools()]
        self.assertIn("db_query", tools)

        tables = self.bridge.call_tool("db_list_tables")["tables"]
        self.assertEqual(tables, ["items"])

        cols = self.bridge.call_tool("db_describe_table", {"table": "items"})["columns"]
        self.assertEqual([c["name"] for c in cols], ["id", "name", "qty"])

        res = self.bridge.call_tool("db_query", {"sql": "SELECT name, qty FROM items WHERE qty > ?", "params": [2]})
        self.assertTrue(res["ok"])
        self.assertEqual(res["rows"], [{"name": "potion", "qty": 5}])

    def test_blocks_mutations_and_injection(self) -> None:
        for bad in (
            "DELETE FROM items",
            "INSERT INTO items (name, qty) VALUES ('x', 1)",
            "DROP TABLE items",
            "SELECT 1; DROP TABLE items",
            "WITH x AS (SELECT 1) DELETE FROM items",
        ):
            with self.assertRaises(ReadOnlyViolationError, msg=f"Should block: {bad}"):
                validate_readonly_sql(bad)
            with self.assertRaises(ReadOnlyViolationError):
                self.bridge.query(bad)


if __name__ == "__main__":
    res = unittest.main(exit=False)
    if res.result.wasSuccessful():
        print("PASS: APEX2-052-R2 db_mcp_helper.py read-only SQLite MCP bridge tests passed.")
    else:
        sys.exit(1)
