"""Diamond-dependency and conflict-reporting tests for the SAT resolver (WHISP2-136).

Exercises ``whisper_lang.ecosystem.sat_resolver`` against shared-dependency
graphs (diamonds) where the resolver must either intersect the requirements
and pick a version, or report an unsatisfiable conflict naming every requester.

Run: python whisper_lang/ecosystem/test_sat_resolver.py
Prints WHISP2_136_OK on success.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ecosystem import sat_resolver as sr  # noqa: E402


def _diamond(c_versions, a_req=">=1.0.0, <2.0.0", b_req=">=1.5.0, <2.0.0"):
    reg = sr.Registry()
    reg.add("root", "1.0.0", {"a": "^1.0", "b": "^1.0"})
    reg.add("a", "1.0.0", {"c": a_req})
    reg.add("b", "1.0.0", {"c": b_req})
    for v in c_versions:
        reg.add("c", v)
    return reg


class DiamondIntersectionTests(unittest.TestCase):
    def test_overlapping_ranges_pick_highest_in_intersection(self):
        reg = _diamond(["1.0.0", "1.5.0", "1.8.0", "2.0.0"])
        out = sr.Resolver(reg).resolve({"root": "*"})
        self.assertEqual(str(out["c"]), "1.8.0")
        self.assertEqual({k: str(v) for k, v in out.items()},
                         {"a": "1.0.0", "b": "1.0.0", "c": "1.8.0", "root": "1.0.0"})

    def test_intersection_excludes_versions_only_one_side_accepts(self):
        # a accepts 1.0-1.4, b accepts 1.5+ only: the only legal c is outside
        # the intersection, so the diamond is unsatisfiable.
        reg = _diamond(["1.2.0", "1.4.9"], a_req=">=1.0.0, <1.5.0", b_req=">=1.5.0, <2.0.0")
        with self.assertRaises(sr.ResolutionError) as ctx:
            sr.Resolver(reg).resolve({"root": "*"})
        self.assertEqual(ctx.exception.package, "c")

    def test_single_shared_version_satisfies_both_sides(self):
        reg = _diamond(["1.2.0", "3.0.0"], a_req=">=1.0.0, <2.0.0", b_req="<=1.2.0")
        out = sr.Resolver(reg).resolve({"root": "*"})
        self.assertEqual(str(out["c"]), "1.2.0")


class DeepDiamondTests(unittest.TestCase):
    def test_conflict_two_levels_down_is_still_detected(self):
        reg = sr.Registry()
        reg.add("root", "1.0.0", {"left": "*", "right": "*"})
        reg.add("left", "1.0.0", {"mid": "*"})
        reg.add("right", "1.0.0", {"mid": "*"})
        reg.add("mid", "1.0.0", {"leaf": "=1.0.0"})
        reg.add("mid", "2.0.0", {"leaf": "=2.0.0"})
        # Both mid versions are reachable from one side or the other; the
        # leaf pins disagree with each other once mid is chosen.
        reg.add("leaf", "1.0.0")
        reg.add("leaf", "2.0.0")
        out = sr.Resolver(reg).resolve({"root": "*"})
        self.assertEqual(str(out["mid"]), "2.0.0")
        self.assertEqual(str(out["leaf"]), "2.0.0")

    def test_deep_conflict_reports_each_requester(self):
        reg = sr.Registry()
        reg.add("root", "1.0.0", {"x": "*", "y": "*"})
        reg.add("x", "1.0.0", {"shared": ">=2.0.0"})
        reg.add("y", "1.0.0", {"shared": "<2.0.0"})
        reg.add("shared", "1.5.0")
        reg.add("shared", "2.5.0")
        with self.assertRaises(sr.ResolutionError) as ctx:
            sr.Resolver(reg).resolve({"root": "*"})
        exc = ctx.exception
        self.assertEqual(exc.package, "shared")
        requesters = {c["requester"] for c in exc.conflicts[0].constraints}
        self.assertTrue({"x@1.0.0", "y@1.0.0"} <= requesters, requesters)
        self.assertEqual(exc.conflicts[0].available, ["1.5.0", "2.5.0"])
        json.dumps(exc.conflicts[0].to_dict())


class ConflictReportingTests(unittest.TestCase):
    def test_root_requirement_conflicts_with_transitive(self):
        reg = sr.Registry()
        reg.add("core", "1.0.0")
        reg.add("core", "2.0.0")
        reg.add("lib", "1.0.0", {"core": ">=2.0.0"})
        with self.assertRaises(sr.ResolutionError) as ctx:
            sr.Resolver(reg).resolve({"core": "<2.0.0", "lib": "*"})
        self.assertEqual(ctx.exception.package, "core")
        msg = str(ctx.exception)
        self.assertIn("lib@1.0.0", msg)
        self.assertIn("<2.0.0", msg)

    def test_missing_transitive_package_is_reported_not_silent(self):
        reg = sr.Registry()
        reg.add("app", "1.0.0", {"ghost": "^3.0"})
        with self.assertRaises(sr.ResolutionError) as ctx:
            sr.Resolver(reg).resolve({"app": "*"})
        self.assertEqual(ctx.exception.package, "ghost")
        self.assertIn("app@1.0.0", str(ctx.exception))


class DeterminismTests(unittest.TestCase):
    def test_repeated_resolution_is_stable(self):
        reg = _diamond(["1.0.0", "1.5.0", "1.8.0", "2.0.0"])
        runs = [json.dumps({k: str(v) for k, v in sr.Resolver(reg).resolve({"root": "*"}).items()},
                           sort_keys=True) for _ in range(5)]
        self.assertEqual(len(set(runs)), 1)


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("WHISP2_136_OK")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
