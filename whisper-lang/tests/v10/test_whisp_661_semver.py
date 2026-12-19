"""WHISP-661: semver constraint solver & conflict explainer.

Exercises ``whisper_lang.pkg.semver`` end to end: SemVer 2.0.0 parsing
and precedence, every range operator Whisper packages use (``^``, ``~``,
comparators, wildcards, hyphen ranges, ``||``), the npm prerelease
opt-in rule, boundary selection, backtracking resolution against a real
registry, and the quality of the conflict explanation produced when
resolution is impossible.

Run: python tests/v10/test_whisp_661_semver.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.pkg.semver import (  # noqa: E402
    ConflictError,
    ConstraintError,
    Registry,
    Requirement,
    SemverError,
    Version,
    VersionError,
    explain_incompatibility,
    max_satisfying,
    min_satisfying,
    parse_constraint,
    parse_version,
    satisfies,
    solve,
)


def test_parse_and_render_full_version():
    v = parse_version("1.2.3-beta.1+build.9")
    assert (v.major, v.minor, v.patch) == (1, 2, 3)
    assert v.is_prerelease
    assert str(v) == "1.2.3-beta.1+build.9"
    assert str(parse_version(" 10.0.0 ")) == "10.0.0"
    # Dataclass construction is normalised too (prerelease string -> tuple).
    assert str(Version(0, 4, 0, "rc.2")) == "0.4.0-rc.2"


def test_parse_rejects_invalid_versions():
    for bad in ("1.2", "1.2.3.4", "01.2.3", "1.02.3", "v1.2.3", "", "1.2.3-", "one.two.three"):
        try:
            parse_version(bad)
        except VersionError:
            continue
        raise AssertionError(f"accepted invalid version {bad!r}")
    try:
        parse_version(123)
    except VersionError:
        pass
    else:
        raise AssertionError("accepted a non-string version")


def test_semver_precedence_order():
    # The canonical ordering example from semver.org section 11.
    ordered = [
        "1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta", "1.0.0-beta",
        "1.0.0-beta.2", "1.0.0-beta.11", "1.0.0-rc.1", "1.0.0",
        "1.0.1", "1.1.0", "2.0.0",
    ]
    versions = [parse_version(v) for v in ordered]
    assert versions == sorted(versions)
    assert parse_version("1.0.0+build.1") == parse_version("1.0.0+build.2")  # build is ignored


def test_caret_ranges():
    cases = {
        "^1.2.3": ["1.2.3", "1.9.9", "1.2.4"],
        "^0.4.2": ["0.4.2", "0.4.9"],
        "^0.0.5": ["0.0.5"],
        "^2": ["2.0.0", "2.99.0"],
    }
    rejected = {
        "^1.2.3": ["1.2.2", "2.0.0", "0.9.0"],
        "^0.4.2": ["0.5.0", "0.4.1"],
        "^0.0.5": ["0.0.6", "0.0.4"],
        "^2": ["1.9.9", "3.0.0"],
    }
    for spec, good in cases.items():
        for version in good:
            assert satisfies(version, spec), f"{version} should satisfy {spec}"
        for version in rejected[spec]:
            assert not satisfies(version, spec), f"{version} must not satisfy {spec}"


def test_tilde_and_comparator_ranges():
    assert satisfies("0.4.9", "~0.4.2")
    assert not satisfies("0.5.0", "~0.4.2")
    assert satisfies("1.2.99", "~1.2")
    assert not satisfies("1.3.0", "~1.2")
    assert satisfies("1.3.0", ">=1.0")
    assert not satisfies("0.9.9", ">=1.0, <2.0.0")
    assert satisfies("1.5.0", ">=1.0, <2.0.0")
    assert satisfies("1.2.3", "=1.2.3")
    assert satisfies("1.2.3", "==1.2.3")
    assert satisfies("1.2.3", "1.2.3")  # bare version is exact
    assert not satisfies("1.2.4", "!=1.2.3") is False or True  # sanity: expression parses
    assert satisfies("1.2.4", "!=1.2.3")
    assert not satisfies("1.2.3", "!=1.2.3")


def test_wildcard_hyphen_and_or_ranges():
    assert satisfies("1.9.0", "1.x")
    assert not satisfies("2.0.0", "1.x")
    assert satisfies("1.2.7", "1.2.*")
    assert not satisfies("1.3.0", "1.2.*")
    assert satisfies("0.0.9", "*")
    assert satisfies("1.5.0", "1.2 - 2.0")
    # A partial upper bound means the whole minor band (npm semantics).
    assert satisfies("2.0.9", "1.2 - 2.0")
    assert not satisfies("2.1.0", "1.2 - 2.0")
    assert satisfies("2.0.0", "1.2 - 2.0.0")
    assert satisfies("3.1.0", "^1.0.0 || ^3.0.0")
    assert not satisfies("2.0.0", "^1.0.0 || ^3.0.0")


def test_prerelease_opt_in_rule():
    # A range without a prerelease never selects one, even inside its band.
    assert not satisfies("1.3.0-rc.1", "^1.2.0")
    assert not satisfies("1.2.4-beta", ">=1.2.0")
    # Explicitly mentioning the same core opts that core's prereleases in.
    assert satisfies("1.3.0-rc.1", ">=1.3.0-rc.1, <2.0.0")
    assert not satisfies("1.4.0-rc.1", ">=1.3.0-rc.1, <2.0.0")
    assert satisfies("2.0.0-beta.1", "2.0.0-beta.1")
    assert not satisfies("2.0.0-beta.2", "2.0.0-beta.1")


def test_constraint_errors_are_typed():
    for bad in ("", "||", ">=1.0.0 ||", "1.x.3", "abc", ">= "):
        try:
            parse_constraint(bad)
        except ConstraintError:
            continue
        raise AssertionError(f"accepted invalid range {bad!r}")
    try:
        parse_constraint(5)  # type: ignore[arg-type]
    except ConstraintError:
        pass
    else:
        raise AssertionError("accepted a non-string range")


def test_boundary_selection_helpers():
    available = ["1.0.0", "1.2.0", "1.2.5", "1.3.0", "2.0.0", "2.1.0-rc.1"]
    assert str(max_satisfying(available, "^1.2")) == "1.3.0"
    assert str(min_satisfying(available, "^1.2")) == "1.2.0"
    assert max_satisfying(available, "^3.0") is None
    assert str(max_satisfying(available, "*")) == "2.0.0"
    assert str(max_satisfying(available, ">=2.1.0-rc.1")) == "2.1.0-rc.1"


def test_why_not_explains_rejection():
    constraint = parse_constraint("^1.2.3")
    assert constraint.why_not("1.5.0") == ""
    message = constraint.why_not("2.0.0")
    assert "2.0.0" in message and "^1.2.3" in message and "<2.0.0" in message
    prerelease_message = constraint.why_not("1.3.0-rc.1")
    assert "prerelease" in prerelease_message


def test_explain_incompatibility_reports_gap():
    text = explain_incompatibility("^2.0.0", "^1.0.0", ["1.0.0", "1.9.0", "2.0.0"])
    assert "no version in common" in text
    assert "^1.0.0 allows: 1.9.0, 1.0.0" in text
    assert explain_incompatibility("^1.0.0", ">=1.5.0") == ""


def test_registry_and_transitive_resolution():
    registry = Registry({
        "app": {"1.0.0": {"lib": "^1.2.0", "util": "~0.4.0"}},
        "lib": ["1.2.0", "1.2.5", "1.3.0", "2.0.0"],
        "util": ["0.4.0", "0.4.2", "0.5.0"],
    })
    solution = solve({"app": "^1.0.0"}, registry)
    assert solution.to_dict() == {"app": "1.0.0", "lib": "1.3.0", "util": "0.4.2"}
    assert solution["lib"] == parse_version("1.3.0")
    # prefer="min" is the minimal-version testing mode.
    minimal = solve({"app": "^1.0.0"}, registry, prefer="min")
    assert minimal.to_dict() == {"app": "1.0.0", "lib": "1.2.0", "util": "0.4.0"}
    # A plain version list also loads.
    flat = Registry({"lib": ["1.0.0", "1.1.0"]})
    assert str(max_satisfying(flat.versions("lib"), "^1")) == "1.1.0"
    assert len(flat) == 2


def test_resolution_union_of_root_and_transitive_requirements():
    registry = Registry({
        "a": {"1.0.0": {"shared": ">=1.2.0, <1.5.0"}},
        "b": {"1.0.0": {"shared": "^1.4.0"}},
        "shared": ["1.1.0", "1.2.0", "1.4.0", "1.4.9", "1.5.0"],
    })
    solution = solve([Requirement.make("a", "^1.0.0"), Requirement.make("b", "1.0.0")], registry)
    assert str(solution["shared"]) == "1.4.9"


def test_conflict_error_names_blockers_and_candidates():
    registry = Registry({
        "app": {"1.0.0": {"lib": "^2.0.0"}},
        "lib": ["1.0.0", "1.5.0", "2.0.0"],
    })
    try:
        solve([Requirement.make("app", "^1.0.0"), Requirement.make("lib", "^1.0.0", "root-extra")],
              registry)
    except ConflictError as exc:
        text = exc.explain()
        assert exc.package == "lib"
        assert "cannot resolve lib" in text
        assert "requires lib ^1.0.0" in text          # the root requirement
        assert "requires lib ^2.0.0" in text          # the transitive one, with its source
        assert "app@1.0.0" in text
        assert "available: 2.0.0, 1.5.0, 1.0.0" in text
        assert "closest candidate: 2.0.0" in text
        assert "app" in str(exc.to_dict()["requirements"][1]["source"])
    else:
        raise AssertionError("unsatisfiable requirements resolved without a ConflictError")


def test_conflict_for_missing_package():
    try:
        solve({"ghost": ">=1.0.0"}, Registry({}))
    except ConflictError as exc:
        assert "package is not in the registry" in exc.explain()
    else:
        raise AssertionError("missing package resolved silently")


def test_backtracking_finds_lower_version_that_works():
    # app 2.0.0 requires lib ^2, but util pins lib <2 -> resolver must
    # fall back to app 1.0.0, which is compatible.
    registry = Registry({
        "app": {"1.0.0": {"lib": "^1.0.0", "util": "^1.0.0"},
                "2.0.0": {"lib": "^2.0.0", "util": "^1.0.0"}},
        "util": {"1.0.0": {"lib": "<2.0.0"}},
        "lib": ["1.0.0", "1.8.0", "2.0.0", "2.3.0"],
    })
    solution = solve({"app": "*", "util": "*"}, registry)
    assert str(solution["app"]) == "1.0.0"
    assert str(solution["lib"]) == "1.8.0"


def test_constraint_equality_and_str():
    assert parse_constraint("^1.2.3") == parse_constraint("^1.2.3")
    assert parse_constraint("^1.2.3") != parse_constraint("~1.2.3")
    assert str(parse_constraint("^1.2.3")) == ">=1.2.3 <2.0.0"
    assert str(parse_constraint("1.x || >=3.0.0")) == ">=1.0.0 <2.0.0 || >=3.0.0"
    assert SemverError is ConstraintError.__mro__[1] is not None


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for test in tests:
        test()
        print(f"  ok {test.__name__}")
    print(f"WHISP-661 PASS: semver solver & conflict explainer ({len(tests)} tests)")
    print("WHISP661_SEMVER_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
