"""Tests for apex/mcp_client/namespace_resolver.py (APEX2-046-R2).

Run:  python -I apex\\mcp_client\\test_namespace_resolver.py   (prints APEX2-046-R2 PASS)
"""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from apex.mcp_client.namespace_resolver import (  # noqa: E402
    MAX_NAME_LEN,
    NamespaceError,
    NamespaceResolver,
)

OPENAI_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class NamingTests(unittest.TestCase):
    def test_exposed_names_are_server_prefixed(self):
        r = NamespaceResolver()
        r.register_server("github", ["search", "read"])
        names = sorted(t.exposed_name for t in r.exposed_tools())
        self.assertEqual(names, ["github__read", "github__search"])

    def test_collisions_are_flagged_and_both_exposed(self):
        r = NamespaceResolver()
        r.register_server("github", ["search"])
        r.register_server("docs", ["search", "fetch"])
        by_name = {t.exposed_name: t for t in r.exposed_tools()}
        self.assertTrue(by_name["github__search"].collides)
        self.assertTrue(by_name["docs__search"].collides)
        self.assertFalse(by_name["docs__fetch"].collides)

    def test_resolve_round_trips_every_tool(self):
        r = NamespaceResolver()
        r.register_server("a", ["x", "y"])
        r.register_server("b", ["x"])
        for t in r.exposed_tools():
            self.assertEqual(r.resolve(t.exposed_name), (t.server_id, t.tool_name))

    def test_output_is_deterministic_regardless_of_registration_order(self):
        r1 = NamespaceResolver()
        r1.register_server("b", ["q"])
        r1.register_server("a", ["p"])
        r2 = NamespaceResolver()
        r2.register_server("a", ["p"])
        r2.register_server("b", ["q"])
        self.assertEqual(
            [t.exposed_name for t in r1.exposed_tools()],
            [t.exposed_name for t in r2.exposed_tools()],
        )

    def test_special_characters_are_sanitised_to_allowed_charset(self):
        r = NamespaceResolver()
        r.register_server("my server.v2", ["get/file path", "ok"])
        for t in r.exposed_tools():
            self.assertRegex(t.exposed_name, OPENAI_NAME)
        self.assertEqual(
            r.resolve(r.exposed_name_for("my server.v2", "get/file path")),
            ("my server.v2", "get/file path"),
        )

    def test_overlong_names_are_truncated_with_hash_and_stay_unique(self):
        r = NamespaceResolver()
        long_tool = "t" * 80
        r.register_server("srv", [long_tool, long_tool + "x"])
        names = [t.exposed_name for t in r.exposed_tools()]
        for n in names:
            self.assertLessEqual(len(n), MAX_NAME_LEN)
            self.assertRegex(n, OPENAI_NAME)
        self.assertEqual(len(set(names)), 2)

    def test_truncation_hash_is_stable_across_instances(self):
        a = NamespaceResolver()
        a.register_server("srv", ["z" * 90])
        b = NamespaceResolver()
        b.register_server("srv", ["z" * 90])
        self.assertEqual(a.exposed_tools()[0].exposed_name, b.exposed_tools()[0].exposed_name)


class ErrorTests(unittest.TestCase):
    def test_duplicate_server_rejected(self):
        r = NamespaceResolver()
        r.register_server("s", ["a"])
        with self.assertRaises(NamespaceError):
            r.register_server("s", ["b"])

    def test_duplicate_tool_within_server_rejected(self):
        r = NamespaceResolver()
        with self.assertRaises(NamespaceError):
            r.register_server("s", ["a", "a"])

    def test_blank_server_and_tool_names_rejected(self):
        r = NamespaceResolver()
        with self.assertRaises(NamespaceError):
            r.register_server("  ", ["a"])
        with self.assertRaises(NamespaceError):
            r.register_server("ok", ["   "])
        with self.assertRaises(NamespaceError):
            r.register_server("ok2", [None])

    def test_unknown_exposed_name_rejected(self):
        r = NamespaceResolver()
        r.register_server("s", ["a"])
        with self.assertRaises(NamespaceError):
            r.resolve("s__missing")

    def test_malformed_exposed_name_rejected(self):
        r = NamespaceResolver()
        for bad in ("has space", "", "x" * 65, None, "dot.name"):
            with self.assertRaises(NamespaceError, msg=repr(bad)):
                r.resolve(bad)

    def test_unregister_removes_tools_and_frees_name(self):
        r = NamespaceResolver()
        r.register_server("s", ["a"])
        r.unregister_server("s")
        self.assertEqual(r.exposed_tools(), [])
        with self.assertRaises(NamespaceError):
            r.resolve("s__a")
        r.register_server("s", ["a"])  # re-registration is allowed after removal
        self.assertEqual(r.resolve("s__a"), ("s", "a"))

    def test_unregister_unknown_server_rejected(self):
        with self.assertRaises(NamespaceError):
            NamespaceResolver().unregister_server("nope")

    def test_collision_after_unregister_still_resolves_correctly(self):
        r = NamespaceResolver()
        r.register_server("a", ["search"])
        r.register_server("b", ["search"])
        r.unregister_server("a")
        flags = {t.exposed_name: t.collides for t in r.exposed_tools()}
        self.assertEqual(flags, {"b__search": False})
        self.assertEqual(r.resolve("b__search"), ("b", "search"))


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("APEX2-046-R2 PASS")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
