"""Tests for the semantic-version SAT dependency resolver (WHISP2-127)."""

import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ecosystem import sat_resolver as sr  # noqa: E402

V = sr.Version.parse


class VersionTests(unittest.TestCase):
    def test_parse_and_format(self):
        v = V("1.2.3")
        self.assertEqual((v.major, v.minor, v.patch, v.prerelease), (1, 2, 3, ()))
        self.assertEqual(str(v), "1.2.3")
        pre = V("2.0.0-beta.1")
        self.assertEqual(pre.prerelease, ("beta", 1))
        self.assertEqual(str(pre), "2.0.0-beta.1")
        self.assertEqual(str(V("v1.0.0+build.5")), "1.0.0")
        self.assertTrue(V("1.0.0-rc.1").is_prerelease)
        self.assertFalse(V("1.0.0").is_prerelease)

    def test_semver_ordering(self):
        ordered = [
            "1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta", "1.0.0-beta",
            "1.0.0-beta.2", "1.0.0-beta.11", "1.0.0-rc.1", "1.0.0",
            "1.0.1", "1.1.0", "2.0.0",
        ]
        versions = [V(s) for s in ordered]
        self.assertEqual(sorted(reversed(versions)), versions)
        self.assertTrue(V("1.0.0") > V("1.0.0-rc.1"))
        self.assertEqual(V("1.0.0+a"), V("1.0.0+b"))
        self.assertNotEqual(V("1.0.0"), V("1.0.1"))

    def test_invalid_versions(self):
        for bad in ["", "abc", "1.2", "1.2.3.4", "1.2.x", "-1.0", "1.0.0-",
                    "1.0.0-01", "1.0.0-beta..1"]:
            with self.subTest(bad=bad):
                with self.assertRaises(sr.VersionError):
                    sr.Version.parse(bad)
        with self.assertRaises(sr.VersionError):
            sr.Version.parse(123)
        with self.assertRaises(sr.VersionError):
            sr.Version(-1, 0, 0)

    def test_version_parse_passthrough(self):
        v = V("1.2.3")
        self.assertIs(sr.Version.parse(v), v)


class ConstraintTests(unittest.TestCase):
    def test_wildcard_and_plain(self):
        any_c = sr.Constraint.parse("*")
        self.assertTrue(any_c.matches(V("1.2.3")))
        self.assertFalse(any_c.matches(V("1.0.0-alpha")))
        self.assertTrue(sr.Constraint.parse("").matches(V("0.0.1")))
        exact = sr.Constraint.parse("1.2.3")
        self.assertTrue(exact.matches(V("1.2.3")))
        self.assertFalse(exact.matches(V("1.2.4")))
        self.assertTrue(sr.Constraint.parse("1.2").matches(V("1.2.9")))
        self.assertFalse(sr.Constraint.parse("1.2").matches(V("1.3.0")))
        self.assertTrue(sr.Constraint.parse("1").matches(V("1.9.9")))
        self.assertFalse(sr.Constraint.parse("1").matches(V("2.0.0")))
        self.assertTrue(sr.Constraint.parse("1.2.x").matches(V("1.2.5")))
        self.assertFalse(sr.Constraint.parse("1.2.x").matches(V("1.3.0")))
        self.assertTrue(sr.Constraint.parse("1.*").matches(V("1.0.0")))
        self.assertFalse(sr.Constraint.parse("1.*").matches(V("2.0.0")))

    def test_comparator_range(self):
        con = sr.Constraint.parse(">=1.0.0, <2.0.0")
        self.assertTrue(con.matches(V("1.0.0")))
        self.assertTrue(con.matches(V("1.9.9")))
        self.assertFalse(con.matches(V("2.0.0")))
        self.assertFalse(con.matches(V("0.9.9")))
        spaced = sr.Constraint.parse(">= 1.0.0, < 2.0.0")
        self.assertTrue(spaced.matches(V("1.5.0")))
        self.assertTrue(sr.Constraint.parse("<=2.0.0").matches(V("2.0.0")))
        self.assertTrue(sr.Constraint.parse(">2.0.0").matches(V("2.0.1")))
        self.assertFalse(sr.Constraint.parse(">2.0.0").matches(V("2.0.0")))
        self.assertTrue(sr.Constraint.parse("==2.0.0").matches(V("2.0.0")))

    def test_caret_ranges(self):
        c1 = sr.Constraint.parse("^1.2.3")
        self.assertTrue(c1.matches(V("1.2.3")))
        self.assertTrue(c1.matches(V("1.9.0")))
        self.assertFalse(c1.matches(V("1.2.2")))
        self.assertFalse(c1.matches(V("2.0.0")))
        c2 = sr.Constraint.parse("^0.2.3")
        self.assertTrue(c2.matches(V("0.2.9")))
        self.assertFalse(c2.matches(V("0.3.0")))
        c3 = sr.Constraint.parse("^0.0.3")
        self.assertTrue(c3.matches(V("0.0.3")))
        self.assertFalse(c3.matches(V("0.0.4")))
        c4 = sr.Constraint.parse("^0.0")
        self.assertTrue(c4.matches(V("0.0.5")))
        self.assertFalse(c4.matches(V("0.1.0")))

    def test_tilde_ranges(self):
        c1 = sr.Constraint.parse("~1.2.3")
        self.assertTrue(c1.matches(V("1.2.9")))
        self.assertFalse(c1.matches(V("1.3.0")))
        c2 = sr.Constraint.parse("~1.2")
        self.assertTrue(c2.matches(V("1.2.0")))
        self.assertFalse(c2.matches(V("1.3.0")))
        c3 = sr.Constraint.parse("~1")
        self.assertTrue(c3.matches(V("1.9.9")))
        self.assertFalse(c3.matches(V("2.0.0")))

    def test_hyphen_ranges(self):
        con = sr.Constraint.parse("1.2.3 - 2.0.0")
        self.assertTrue(con.matches(V("1.2.3")))
        self.assertTrue(con.matches(V("2.0.0")))
        self.assertFalse(con.matches(V("1.2.2")))
        self.assertFalse(con.matches(V("2.0.1")))
        partial = sr.Constraint.parse("1.2 - 2.3")
        self.assertTrue(partial.matches(V("2.3.9")))
        self.assertFalse(partial.matches(V("2.4.0")))
        self.assertFalse(partial.matches(V("1.1.9")))

    def test_prerelease_matching_rules(self):
        self.assertFalse(sr.Constraint.parse(">=1.0.0").matches(V("2.0.0-beta.1")))
        pre = sr.Constraint.parse(">=2.0.0-beta.1")
        self.assertTrue(pre.matches(V("2.0.0-beta.2")))
        self.assertTrue(pre.matches(V("2.0.0")))
        self.assertTrue(pre.matches(V("2.0.0-rc.1")))
        self.assertFalse(pre.matches(V("2.1.0-beta.1")))
        self.assertTrue(sr.Constraint.parse("=2.0.0-beta.1").matches(V("2.0.0-beta.1")))

    def test_invalid_constraints(self):
        for bad in ["not-a-version", ">>1.0.0", "=>1.0.0", "1.0.0 - ", "^abc",
                    ">=1.0.0 || <2.0.0", ">=", "1.2.3.4"]:
            with self.subTest(bad=bad):
                with self.assertRaises(sr.ResolverError):
                    sr.Constraint.parse(bad)
        con = sr.Constraint.parse(">=1.0.0, <2.0.0")
        self.assertIs(sr.Constraint.parse(con), con)
        self.assertIn(">=1.0.0", str(con))
        self.assertIn("Constraint(", repr(con))


class RegistryTests(unittest.TestCase):
    def test_add_versions_and_contains(self):
        reg = sr.Registry()
        reg.add("a", "1.0.0", {"b": "^1.0"})
        reg.add("a", "2.0.0")
        reg.add_spec(sr.PackageSpec("b", V("1.5.0"), {}))
        self.assertIn("a", reg)
        self.assertIn("b", reg)
        self.assertEqual([str(v) for v in reg.versions("a")], ["2.0.0", "1.0.0"])
        self.assertEqual([str(v) for v in reg.versions("a", descending=False)],
                         ["1.0.0", "2.0.0"])
        self.assertEqual(reg.get("a", V("1.0.0")).dependencies, {"b": "^1.0"})
        self.assertEqual(reg.versions("missing"), [])
        self.assertEqual(reg.package_names(), ["a", "b"])
        with self.assertRaises(sr.ResolverError):
            reg.add("a", "1.0.0")
        with self.assertRaises(sr.ResolverError):
            reg.add("bad name!", "1.0.0")
        with self.assertRaises(sr.ResolverError):
            reg.add("c", "1.0.0", {"d": ">>nope"})

    def test_from_dict_formats_and_roundtrip(self):
        reg = sr.Registry.from_dict({
            "packages": {
                "a": {
                    "1.0.0": {"dependencies": {"b": ">=1.0.0"}},
                    "1.2.0": {},
                },
                "b": {"1.5.0": None},
            }
        })
        self.assertEqual(reg.get("a", V("1.0.0")).dependencies, {"b": ">=1.0.0"})
        self.assertEqual(reg.get("a", V("1.2.0")).dependencies, {})
        self.assertEqual(reg.get("b", V("1.5.0")).dependencies, {})
        data = reg.to_dict()
        again = sr.Registry.from_dict(data)
        self.assertEqual(again.to_dict(), data)
        flat = sr.Registry.from_dict({"c": {"1.0.0": {"d": "^1.0"}}})
        self.assertEqual(flat.get("c", V("1.0.0")).dependencies, {"d": "^1.0"})
        with self.assertRaises(sr.ResolverError):
            sr.Registry.from_dict(["not", "a", "mapping"])
        with self.assertRaises(sr.ResolverError):
            sr.Registry.from_dict({"packages": {"a": {"1.0.0": 42}}})
        with self.assertRaises(sr.ResolverError):
            sr.Registry.from_json("{bad json")


class ParseRequirementTests(unittest.TestCase):
    def test_parse_package_requirement(self):
        name, con = sr.parse_package_requirement("a@^1.2.0")
        self.assertEqual(name, "a")
        self.assertTrue(con.matches(V("1.5.0")))
        name, con = sr.parse_package_requirement("pkg-name>=2.0.0")
        self.assertEqual(name, "pkg-name")
        self.assertTrue(con.matches(V("2.1.0")))
        name, con = sr.parse_package_requirement("solo")
        self.assertEqual(name, "solo")
        self.assertTrue(con.matches(V("9.9.9")))
        name, con = sr.parse_package_requirement("a @ ~1.2")
        self.assertEqual(name, "a")
        self.assertFalse(con.matches(V("1.3.0")))
        name, con = sr.parse_package_requirement("a@>=1.0, <2.0")
        self.assertTrue(con.matches(V("1.5.0")))
        with self.assertRaises(sr.ResolverError):
            sr.parse_package_requirement("")
        with self.assertRaises(sr.ResolverError):
            sr.parse_package_requirement("bad name@^1.0")
        with self.assertRaises(sr.ResolverError):
            sr.parse_package_requirement("a@not-a-version")


def make_registry():
    reg = sr.Registry()
    reg.add("a", "1.0.0", {"b": "^1.0.0"})
    reg.add("a", "1.2.0", {"b": "^1.0.0"})
    reg.add("a", "2.0.0", {"b": "^2.0.0"})
    reg.add("b", "1.0.0")
    reg.add("b", "1.5.0")
    reg.add("b", "2.1.0")
    return reg


class ResolverTests(unittest.TestCase):
    def test_simple_highest_selection(self):
        reg = make_registry()
        out = sr.Resolver(reg).resolve({"a": "^1.0.0"})
        self.assertEqual({k: str(v) for k, v in out.items()},
                         {"a": "1.2.0", "b": "1.5.0"})
        out2 = sr.Resolver(reg).resolve({"a": ">=2.0.0"})
        self.assertEqual({k: str(v) for k, v in out2.items()},
                         {"a": "2.0.0", "b": "2.1.0"})

    def test_transitive_chain(self):
        reg = sr.Registry()
        reg.add("app", "1.0.0", {"lib": ">=1.0.0, <2.0.0"})
        reg.add("lib", "1.4.0", {"core": "~2.1.0"})
        reg.add("lib", "2.0.0", {"core": "~3.0.0"})
        reg.add("core", "2.1.0")
        reg.add("core", "2.1.5")
        reg.add("core", "2.2.0")
        reg.add("core", "3.0.0")
        out = sr.Resolver(reg).resolve({"app": "*"})
        self.assertEqual({k: str(v) for k, v in out.items()},
                         {"app": "1.0.0", "core": "2.1.5", "lib": "1.4.0"})

    def test_diamond_intersection_highest(self):
        reg = sr.Registry()
        reg.add("root", "1.0.0", {"a": "^1.0", "b": "^1.0"})
        reg.add("a", "1.0.0", {"c": ">=1.0.0, <2.0.0"})
        reg.add("b", "1.0.0", {"c": ">=1.5.0, <2.0.0"})
        for ver in ["1.0.0", "1.5.0", "1.8.0", "2.0.0"]:
            reg.add("c", ver)
        out = sr.Resolver(reg).resolve({"root": "*"})
        self.assertEqual(str(out["c"]), "1.8.0")
        self.assertEqual({k: str(v) for k, v in out.items()},
                         {"a": "1.0.0", "b": "1.0.0", "c": "1.8.0", "root": "1.0.0"})

    def test_backtracks_from_highest_choice(self):
        reg = sr.Registry()
        reg.add("root", "1.0.0", {"a": "*", "b": "*"})
        reg.add("a", "2.0.0", {"c": ">=2.0.0"})
        reg.add("a", "1.0.0", {"c": ">=1.0.0, <2.0.0"})
        reg.add("b", "1.0.0", {"c": "<2.0.0"})
        reg.add("c", "1.5.0")
        reg.add("c", "2.0.0")
        out = sr.Resolver(reg).resolve({"root": "*"})
        self.assertEqual(str(out["a"]), "1.0.0")
        self.assertEqual(str(out["c"]), "1.5.0")

    def test_backtracks_when_dependency_missing(self):
        reg = sr.Registry()
        reg.add("a", "2.0.0", {"ghost": ">=1.0.0"})
        reg.add("a", "1.0.0")
        out = sr.Resolver(reg).resolve({"a": "*"})
        self.assertEqual(str(out["a"]), "1.0.0")

    def test_prefer_pin_overrides_highest(self):
        reg = make_registry()
        res = sr.Resolver(reg, prefer={"a": "1.0.0"})
        out = res.resolve({"a": "^1.0.0"})
        self.assertEqual(str(out["a"]), "1.0.0")
        # Incompatible pin is ignored.
        res2 = sr.Resolver(reg, prefer={"a": "2.0.0"})
        self.assertEqual(str(res2.resolve({"a": "^1.0.0"})["a"]), "1.2.0")

    def test_conflict_reporting_diamond(self):
        reg = sr.Registry()
        reg.add("root", "1.0.0", {"a": "*", "b": "*"})
        reg.add("a", "2.0.0", {"c": ">=2.0.0"})
        reg.add("b", "1.0.0", {"c": "<2.0.0"})
        reg.add("c", "1.5.0")
        reg.add("c", "2.0.0")
        with self.assertRaises(sr.ResolutionError) as ctx:
            sr.Resolver(reg).resolve({"root": "*"})
        exc = ctx.exception
        self.assertEqual(exc.package, "c")
        msg = str(exc)
        self.assertIn("cannot resolve dependency 'c'", msg)
        self.assertIn("a@2.0.0", msg)
        self.assertIn(">=2.0.0", msg)
        self.assertIn("b@1.0.0", msg)
        self.assertIn("<2.0.0", msg)
        self.assertIn("1.5.0, 2.0.0", msg)
        c0 = exc.conflicts[0]
        self.assertEqual(c0.package, "c")
        self.assertEqual(c0.available, ["1.5.0", "2.0.0"])
        data = c0.to_dict()
        json.dumps(data)
        self.assertEqual(len(data["constraints"]), 2)

    def test_conflict_missing_dependency_and_root(self):
        reg = sr.Registry()
        reg.add("a", "1.0.0", {"missing": "^1.0"})
        with self.assertRaises(sr.ResolutionError) as ctx:
            sr.Resolver(reg).resolve({"a": "*"})
        self.assertEqual(ctx.exception.package, "missing")
        self.assertIn("package not in registry", str(ctx.exception))
        self.assertIn("available: (none)", str(ctx.exception))
        with self.assertRaises(sr.ResolutionError) as ctx2:
            sr.Resolver(reg).resolve({"absent": "*"})
        self.assertEqual(ctx2.exception.package, "absent")

    def test_invalid_requirements(self):
        reg = make_registry()
        with self.assertRaises(sr.ResolverError):
            sr.Resolver(reg).resolve({"bad name": "*"})
        with self.assertRaises(sr.ResolverError):
            sr.Resolver(reg).resolve(["a"])
        with self.assertRaises(sr.ResolverError):
            sr.Resolver(object())
        with self.assertRaises(sr.ResolutionError):
            sr.Resolver(reg, max_steps=1).resolve({"a": "*"})

    def test_cycles_resolve_and_install_order(self):
        reg = sr.Registry()
        reg.add("a", "1.0.0", {"b": "^1.0"})
        reg.add("b", "1.0.0", {"a": "^1.0"})
        reg.add("c", "1.0.0")
        out = sr.Resolver(reg).resolve({"a": "*"})
        self.assertEqual({k: str(v) for k, v in out.items()}, {"a": "1.0.0", "b": "1.0.0"})
        order = sr.install_order(reg, out)
        self.assertEqual([n for n, _ in order], ["b", "a"])

    def test_install_order_deps_first(self):
        reg = sr.Registry()
        reg.add("root", "1.0.0", {"a": "^1.0", "b": "^1.0"})
        reg.add("a", "1.0.0", {"c": "^1.0"})
        reg.add("b", "1.0.0", {"c": "^1.0"})
        reg.add("c", "1.0.0")
        out = sr.Resolver(reg).resolve({"root": "*"})
        order = sr.install_order(reg, out)
        names = [n for n, _ in order]
        self.assertEqual(names, ["c", "a", "b", "root"])
        self.assertEqual(order[-1][0], "root")
        self.assertEqual(order[0][1], V("1.0.0"))
        with self.assertRaises(sr.ResolverError):
            sr.install_order(reg, {"ghost": "1.0.0"})


class CliTests(unittest.TestCase):
    REGISTRY = {
        "a": {
            "1.0.0": {"dependencies": {"b": "^1.0"}},
            "1.2.0": {"dependencies": {"b": "^1.0"}},
            "2.0.0": {"dependencies": {"b": "^2.0"}},
        },
        "b": {"1.5.0": {}, "2.1.0": {}},
    }
    UNSAT = {
        "a": {"2.0.0": {"dependencies": {"c": ">=2.0.0"}}},
        "b": {"1.0.0": {"dependencies": {"c": "<2.0.0"}}},
        "c": {"1.5.0": {}, "2.0.0": {}},
    }

    def _write(self, td, data):
        p = Path(td) / "registry.json"
        p.write_text(json.dumps(data), encoding="utf-8")
        return p

    def test_cli_resolve_json_and_human(self):
        with tempfile.TemporaryDirectory() as td:
            path = self._write(td, self.REGISTRY)
            buf = StringIO()
            with redirect_stdout(buf):
                rc = sr.main(["--registry", str(path), "--root", "a@^1.0", "--json"])
            self.assertEqual(rc, 0)
            data = json.loads(buf.getvalue())
            self.assertTrue(data["ok"])
            self.assertEqual(data["resolved"], {"a": "1.2.0", "b": "1.5.0"})
            self.assertEqual(data["install_order"], [["b", "1.5.0"], ["a", "1.2.0"]])
            buf = StringIO()
            with redirect_stdout(buf):
                rc = sr.main(["--registry", str(path), "--root", "a>=2.0.0"])
            self.assertEqual(rc, 0)
            text = buf.getvalue()
            self.assertIn("b == 2.1.0", text)
            self.assertIn("a == 2.0.0", text)
            self.assertLess(text.index("b == 2.1.0"), text.index("a == 2.0.0"))

    def test_cli_prefer_pin(self):
        with tempfile.TemporaryDirectory() as td:
            path = self._write(td, self.REGISTRY)
            buf = StringIO()
            with redirect_stdout(buf):
                rc = sr.main(["--registry", str(path), "--root", "a@^1.0",
                              "--prefer", "a=1.0.0", "--json"])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(buf.getvalue())["resolved"]["a"], "1.0.0")

    def test_cli_conflict_returns_one(self):
        with tempfile.TemporaryDirectory() as td:
            path = self._write(td, self.UNSAT)
            err = StringIO()
            with redirect_stderr(err):
                rc = sr.main(["--registry", str(path), "--root", "a", "b"])
            self.assertEqual(rc, 1)
            msg = err.getvalue()
            self.assertIn("resolution failed", msg)
            self.assertIn("cannot resolve dependency 'c'", msg)
            self.assertIn("a@2.0.0", msg)
            self.assertIn("b@1.0.0", msg)

    def test_cli_errors_return_two(self):
        err = StringIO()
        with redirect_stderr(err):
            rc = sr.main(["--registry", "Z:/missing/registry.json", "--root", "a"])
        self.assertEqual(rc, 2)
        self.assertIn("not found", err.getvalue())
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "bad.json"
            path.write_text("{not json", encoding="utf-8")
            err = StringIO()
            with redirect_stderr(err):
                rc = sr.main(["--registry", str(path), "--root", "a"])
            self.assertEqual(rc, 2)
            self.assertIn("invalid registry JSON", err.getvalue())
            path2 = self._write(td, self.REGISTRY)
            err = StringIO()
            with redirect_stderr(err):
                rc = sr.main(["--registry", str(path2), "--root", "a@>>bad"])
            self.assertEqual(rc, 2)
            err = StringIO()
            with redirect_stderr(err):
                rc = sr.main(["--registry", str(path2), "--root", "a",
                              "--prefer", "no-equals"])
            self.assertEqual(rc, 2)

    def test_module_token(self):
        self.assertEqual(sr.PASS_TOKEN, "WHISP2_127_OK")


if __name__ == "__main__":
    unittest.main()
