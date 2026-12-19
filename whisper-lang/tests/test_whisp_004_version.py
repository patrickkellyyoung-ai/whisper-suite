"""WHISP-004: edition/version parser and experimental feature-flag checker.

    pytest tests/test_whisp_004_version.py     |     python tests/test_whisp_004_version.py
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "whisper_lang").is_dir():  # a copy run by the mutation harness
    ROOT = Path.home() / "Desktop" / "Projects" / "whisper_lang"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_SIBLING = Path(__file__).resolve().parent / "version_policy.py"
if _SIBLING.is_file():  # mutation harness: test the mutated sibling under its real dotted name
    import whisper_lang  # noqa: F401

    _spec = importlib.util.spec_from_file_location("whisper_lang.version_policy", str(_SIBLING))
    V = importlib.util.module_from_spec(_spec)
    sys.modules["whisper_lang.version_policy"] = V
    _spec.loader.exec_module(V)
else:
    from whisper_lang import version_policy as V


def codes(result, severity=None):
    return [d.code for d in result.diagnostics if severity is None or d.severity == severity]


HEADER = "#! edition 2026\n#! feature wasm_target\nlet x = 1\n"


# --------------------------------------------------------------------------- versions
@pytest.mark.parametrize("text, expected", [("0.1.0", (0, 1, 0, ())), ("10.20.30", (10, 20, 30, ())),
                                            ("1.2.3-alpha.1", (1, 2, 3, ("alpha", "1"))), ("1.0.0-0", (1, 0, 0, ("0",))),
                                            ("0.0.0", (0, 0, 0, ())), (" 2.0.1 ", (2, 0, 1, ()))])
def test_version_parse_valid(text, expected):
    v = V.Version.parse(text)
    assert (v.major, v.minor, v.patch, v.pre) == expected
    assert str(v) == text.strip()


@pytest.mark.parametrize("bad", ["", "1", "1.2", "1.2.3.4", "01.2.3", "1.02.3", "1.2.03", "a.b.c", "1.2.3-", "1.2.3-01",
                                 "1.2.3-a..b", "1.2.3+build", "-1.0.0", "1.2.3 4", "9999999999.0.0", None, 5, 1.5])
def test_version_parse_invalid(bad):
    with pytest.raises(V.VersionError) as exc:
        V.Version.parse(bad)
    msg = str(exc.value)
    assert (repr(bad) in msg) if isinstance(bad, str) else ("must be a string" in msg)


def test_version_ordering_follows_semver():
    order = ["0.0.1", "0.1.0-alpha", "0.1.0-alpha.1", "0.1.0-alpha.beta", "0.1.0-beta", "0.1.0-beta.2", "0.1.0-beta.11",
             "0.1.0-rc.1", "0.1.0", "0.1.1", "0.2.0", "1.0.0", "1.0.1", "2.0.0", "10.0.0"]
    parsed = [V.Version.parse(t) for t in order]
    for i, a in enumerate(parsed):
        for j, b in enumerate(parsed):
            assert (a < b) == (i < j) and (a > b) == (i > j) and (a <= b) == (i <= j) and (a >= b) == (i >= j), (a, b)
    assert V.Version.parse("1.2.3") == V.Version.parse(" 1.2.3 ") and V.Version.parse("1.2.3") != V.Version.parse("1.2.4")
    assert V.Version.parse("1.2.3-rc.1").is_prerelease and not V.Version.parse("1.2.3").is_prerelease


# --------------------------------------------------------------------------- requirements
@pytest.mark.parametrize("req, yes, no", [
    ("0.1.0", ["0.1.0", "0.1.9"], ["0.0.9", "0.2.0", "1.0.0"]),                  # bare = caret (0.x pins the minor)
    ("^1.2.3", ["1.2.3", "1.9.0"], ["1.2.2", "2.0.0"]),
    ("^0.0.3", ["0.0.3"], ["0.0.4", "0.0.2"]),
    ("^0.1", ["0.1.0", "0.1.7"], ["0.2.0", "0.0.9"]),
    ("^1", ["1.0.0", "1.9.9"], ["2.0.0", "0.9.9"]),
    ("~1.2.3", ["1.2.3", "1.2.9"], ["1.3.0", "1.2.2"]),
    ("~1", ["1.0.0", "1.9.0"], ["2.0.0"]),
    ("~0.1", ["0.1.0", "0.1.5"], ["0.2.0"]),
    (">=0.1", ["0.1.0", "0.2.0", "5.0.0"], ["0.0.9"]),
    (">0.1", ["0.2.0", "1.0.0"], ["0.1.0", "0.1.9"]),
    (">0.1.0", ["0.1.1"], ["0.1.0"]),
    ("<0.3", ["0.2.9", "0.0.1"], ["0.3.0"]),
    ("<=0.3", ["0.3.9"], ["0.4.0"]),
    ("<=0.3.0", ["0.3.0"], ["0.3.1"]),
    ("=0.1.0", ["0.1.0"], ["0.1.1", "0.0.9"]),
    ("=0.1", ["0.1.0", "0.1.4"], ["0.2.0"]),
    ("=1", ["1.0.0", "1.8.0"], ["2.0.0"]),
    (">=0.1, <0.3", ["0.1.0", "0.2.9"], ["0.0.9", "0.3.0"]),
    (">=0.1,<0.2,!=" if False else ">=0.1,<0.2", ["0.1.5"], ["0.2.0"]),
    ("*", ["0.0.1", "99.0.0"], []),
])
def test_requirement_matching(req, yes, no):
    r = V.VersionReq(req)
    for v in yes:
        assert r.matches(V.Version.parse(v)), f"{req} should accept {v}"
    for v in no:
        assert not r.matches(V.Version.parse(v)), f"{req} should reject {v}"
    assert str(r) == req.strip()


@pytest.mark.parametrize("req, pre", [("^0.1", "0.2.0-beta"), ("^0.1.0", "0.2.0-alpha"), ("^1.2", "2.0.0-rc.1"),
                                      ("^0.0.3", "0.0.4-pre"), ("~1.2.3", "1.3.0-beta"), ("~1", "2.0.0-beta"),
                                      ("=0.1", "0.2.0-beta"), ("=1", "2.0.0-beta"), (">0.1", "0.1.5-beta"),
                                      ("<=0.3", "0.4.0-beta"), ("<0.3", "0.3.0-beta"), (">=0.1,<0.2", "0.2.0-beta")])
def test_upper_bounds_never_admit_a_prerelease_of_the_bound(req, pre):
    assert not V.VersionReq(req).matches(V.Version.parse(pre)), f"{req} must not accept {pre}"


def test_prerelease_matching_follows_cargo_rules():
    assert not V.VersionReq(">=0.1.0").matches(V.Version.parse("0.2.0-beta"))
    assert not V.VersionReq("*").matches(V.Version.parse("0.2.0-beta"))
    assert V.VersionReq(">=0.2.0-alpha").matches(V.Version.parse("0.2.0-beta"))
    assert not V.VersionReq(">=0.2.0-alpha").matches(V.Version.parse("0.3.0-beta"))
    assert V.VersionReq("=0.2.0-rc.1").matches(V.Version.parse("0.2.0-rc.1"))
    assert not V.VersionReq("=0.2.0-rc.1").matches(V.Version.parse("0.2.0"))
    assert V.VersionReq(">=0.1.0").matches(V.Version.parse("0.2.0"))


@pytest.mark.parametrize("bad", ["", "   ", ">=", "abc", ">=1.2.3.4", "1.2.x", ">=0.1,", ",", "^^1", ">= ", None, 3, ["1"]])
def test_requirement_parse_errors(bad):
    with pytest.raises(V.VersionError) as exc:
        V.VersionReq(bad)
    msg = str(exc.value)
    assert "non-empty string" in msg or "empty comparator" in msg or bad.strip() in msg, msg


# --------------------------------------------------------------------------- editions
def test_declared_and_default_editions():
    r = V.check_policy("#! edition 2026\nlet x = 1\n")
    assert (r.edition, r.edition_source, r.ok, r.diagnostics) == (2026, "declared", True, [])
    d = V.check_policy("let x = 1\n")
    assert (d.edition, d.edition_source, d.ok, d.features) == (2026, "default", True, ())
    assert V.check_policy("#! edition edition2026\n").edition == 2026  # "edition2026" spelling accepted


def test_future_edition_is_rejected_with_an_upgrade_hint():
    r = V.check_policy("#! edition 2027\n")
    (d,) = r.errors
    assert (d.code, d.line, d.column) == ("WH0002", 1, 1) and "newer than this toolchain" in d.message
    assert "upgrade whisper" in d.hint and "2026" in d.hint and not r.ok
    assert r.edition == 2026, "an unusable edition falls back to the latest only for further checking, never silently accepted"


@pytest.mark.parametrize("year", ["2015", "2025", "1999", "0001"])
def test_older_or_unknown_edition_is_rejected(year):
    r = V.check_policy(f"#! edition {year}\n")
    assert codes(r, "error") == ["WH0003"] and "not a supported edition" in r.errors[0].message


@pytest.mark.parametrize("bad", ["abc", "26", "20266", "2026.1", "twenty", "2026a", "-2026", "20 26"])
def test_malformed_edition_is_rejected(bad):
    r = V.check_policy(f"#! edition {bad}\n")
    assert codes(r, "error") == ["WH0001"] and "four-digit year" in r.errors[0].message


def test_edition_requiring_a_newer_toolchain():
    reg = V.Registry([], [V.EditionInfo(2026, "0.1.0"), V.EditionInfo(2028, "0.5.0")])
    r = V.check_policy("#! edition 2028\n", registry=reg, toolchain="0.1.0")
    assert codes(r, "error") == ["WH0002"] and "needs whisper >= 0.5.0" in r.errors[0].message
    assert V.check_policy("#! edition 2028\n", registry=reg, toolchain="0.5.0").ok
    assert V.check_policy("#! edition 2028\n", registry=reg, toolchain="0.6.2").edition == 2028


# --------------------------------------------------------------------------- feature flags
def test_unknown_flags_are_rejected_with_a_suggestion():
    r = V.check_policy("#! feature wasm_targt\n")
    (d,) = r.errors
    assert (d.code, d.hint) == ("WH0010", "did you mean `wasm_target`?")
    assert d.line == 1 and d.length == len("wasm_targt")
    far = V.check_policy("#! feature zzzzzz\n").errors[0]
    assert far.code == "WH0010" and "known features:" in far.hint and "wasm_target" in far.hint
    assert V.check_policy("#! feature zzzzzz\n").features == ()


def test_experimental_features_need_the_nightly_channel():
    stable = V.check_policy(HEADER)
    (d,) = stable.errors
    assert d.code == "WH0011" and "nightly" in d.message and "--channel nightly" in d.hint
    assert stable.features == ()
    nightly = V.check_policy(HEADER, channel="nightly")
    assert nightly.ok and nightly.features == ("wasm_target",) and nightly.diagnostics == []
    assert nightly.channel == "nightly" and stable.channel == "stable"


def test_stable_feature_flags_warn_but_pass():
    r = V.check_policy("#! feature pyimport, generics\n")
    assert r.ok and codes(r, "warning") == ["WH0012", "WH0012"]
    assert r.features == ("pyimport", "generics") and "no longer needed" in r.warnings[0].message


def test_stable_since_is_reported():
    reg = V.Registry([V.Feature("shiny", "stable", "0.1.0", stable_in="0.1.0")], [V.EditionInfo(2026)])
    r = V.check_policy("#! feature shiny\n", registry=reg)
    assert "since whisper 0.1.0" in r.warnings[0].message


def test_deprecated_feature_warns_with_replacement_but_is_enabled():
    r = V.check_policy("#! feature implicit_move\n")
    assert r.ok and r.features == ("implicit_move",)
    assert (r.warnings[0].code, r.warnings[0].hint) == ("WH0013", "use move instead")


def test_removed_feature_is_an_error_with_replacement():
    r = V.check_policy("#! feature ambient_authority\n")
    (d,) = r.errors
    assert d.code == "WH0014" and "removed in whisper 0.1.0" in d.message and "explicit capability" in d.hint
    assert r.features == ()


def test_duplicate_flags_warn_once_and_enable_once():
    r = V.check_policy("#! feature const_fn, const_fn\n#! feature const_fn\n", channel="nightly")
    assert r.ok and r.features == ("const_fn",) and codes(r, "warning") == ["WH0015", "WH0015"]


@pytest.mark.parametrize("name", ["Wasm", "1abc", "has-dash", "has space", "a" * 65, "wasm.target", "ünï"])
def test_malformed_feature_names(name):
    r = V.check_policy(f"#! feature {name}\n") if " " not in name else V.check_mapping({"features": [name]})
    assert codes(r, "error") == ["WH0017"] and r.features == ()


def test_empty_feature_in_a_list():
    r = V.check_policy("#! feature pyimport,,generics\n")
    assert "WH0017" in codes(r, "error") and "empty feature name" in " ".join(d.message for d in r.errors)


def test_feature_needing_a_newer_edition_or_toolchain():
    reg = V.Registry([V.Feature("late", "stable", "0.1.0", edition_min=2028), V.Feature("future", "stable", "0.9.0")],
                     [V.EditionInfo(2026), V.EditionInfo(2028)])
    r = V.check_policy("#! edition 2026\n#! feature late\n", registry=reg)
    assert codes(r, "error") == ["WH0016"] and "edition 2028 or later (using 2026)" in r.errors[0].message
    assert "set `#! edition 2028`" == r.errors[0].hint
    assert V.check_policy("#! edition 2028\n#! feature late\n", registry=reg).ok is True
    r2 = V.check_policy("#! feature future\n", registry=reg, toolchain="0.1.0")
    assert codes(r2, "error") == ["WH0018"] and "needs whisper >= 0.9.0" in r2.errors[0].message
    assert V.check_policy("#! feature future\n", registry=reg, toolchain="0.9.0").ok


def test_feature_edition_check_uses_the_latest_edition_when_none_is_declared():
    reg = V.Registry([V.Feature("late", "stable", "0.1.0", edition_min=2028)], [V.EditionInfo(2026), V.EditionInfo(2028)])
    assert V.check_policy("#! feature late\n", registry=reg).ok  # default edition is the latest (2028)


def test_each_flag_gets_its_own_span():
    r = V.check_policy("#! feature wasm_targt, const_fnn\n")
    spans = [(d.line, d.column, d.length) for d in r.errors]
    assert spans == [(1, 12, 10), (1, 24, 9)]
    assert V.check_policy("   #! feature nope\n").errors[0].column == 15  # indented directive keeps true columns
    third = V.check_policy("#! feature pyimport,   bogus,x_y_z\n").errors
    assert [(d.column, d.length) for d in third] == [(24, 5), (30, 5)]   # padding inside the list is skipped


def test_empty_feature_entry_points_at_the_stray_comma():
    r = V.check_policy("#! feature pyimport,,generics\n")
    empty = [d for d in r.errors if "empty feature name" in d.message]
    assert [(d.line, d.column, d.length) for d in empty] == [(1, 21, 1)]
    spaced = V.check_policy("#! feature pyimport,   ,generics\n").errors
    assert [(d.column, d.length) for d in spaced] == [(21, 3)]


def test_value_objects_are_immutable():
    import dataclasses
    d = V.Diagnostic("WH0001", "error", "m")
    f = V.Feature("x", "stable")
    e = V.EditionInfo(2026)
    v = V.Version.parse("1.2.3")
    for obj, attr in ((d, "code"), (f, "name"), (e, "year"), (v, "major")):
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(obj, attr, "changed" if attr != "year" and attr != "major" else 9)
    comparator = V.VersionReq("^1.2").comparators[0]
    with pytest.raises(dataclasses.FrozenInstanceError):
        comparator.op = "<"
    assert (comparator.op, str(comparator.version)) == (">=", "1.2.0")
    directive = V.parse_directives("#! edition 2026\n")[0][0]
    with pytest.raises(dataclasses.FrozenInstanceError):
        directive.key = "x"
    assert directive.key == "edition"
    assert (d.code, f.name, e.year, v.major) == ("WH0001", "x", 2026, 1)


def test_registry_validation():
    with pytest.raises(ValueError):
        V.Registry([V.Feature("x", "wobbly")], [V.EditionInfo(2026)])
    with pytest.raises(ValueError):
        V.Registry([V.Feature("Bad", "stable")], [V.EditionInfo(2026)])
    with pytest.raises(ValueError):
        V.Registry([V.Feature("x", "stable"), V.Feature("x", "stable")], [V.EditionInfo(2026)])
    with pytest.raises(ValueError):
        V.Registry([V.Feature("x", "stable", "nope")], [V.EditionInfo(2026)])
    with pytest.raises(ValueError):
        V.Registry([], [])
    reg = V.Registry([], [V.EditionInfo(2030), V.EditionInfo(2026)])
    assert (reg.supported_years, reg.latest_edition) == ([2026, 2030], 2030)


def test_default_registry_contents_are_consistent():
    feats = V.DEFAULT_REGISTRY.features
    assert {"pyimport", "wasm_target", "implicit_move", "ambient_authority"} <= set(feats)
    assert {f.status for f in feats.values()} == {"stable", "experimental", "deprecated", "removed"}
    assert V.DEFAULT_REGISTRY.supported_years == [2026]
    assert all(V.Version.parse(f.since) <= V.Version.parse(V.TOOLCHAIN_VERSION) for f in feats.values())


# --------------------------------------------------------------------------- toolchain requirement
def test_toolchain_requirement_checked_against_the_running_version():
    assert V.check_policy("#! whisper >=0.1\n").ok
    r = V.check_policy("#! whisper >=0.2\n")
    (d,) = r.errors
    assert d.code == "WH0020" and "requires whisper >=0.2, but the toolchain is 0.1.0" in d.message
    assert V.check_policy("#! whisper >=0.2\n", toolchain="0.2.5").ok
    assert V.check_policy("#! whisper ^0.1\n", toolchain="0.1.9").requirement == "^0.1"
    assert V.check_policy("#! whisper <0.1\n").has("WH0020")


@pytest.mark.parametrize("bad", ["abc", ">=", "1.2.3.4", ">=0.1,"])
def test_malformed_toolchain_requirement(bad):
    r = V.check_policy(f"#! whisper {bad}\n")
    assert codes(r, "error") == ["WH0021"] and "is not a valid" in r.errors[0].message or "empty comparator" in r.errors[0].message


# --------------------------------------------------------------------------- directive placement
def test_directives_after_code_are_rejected():
    r = V.check_policy("let x = 1\n#! edition 2026\n")
    (d,) = r.errors
    assert d.code == "WH0030" and d.line == 2 and "file header" in d.message
    ok = V.check_policy("# a normal comment\n\n#! edition 2026\n# another\n#! feature pyimport\nlet x = 1\n")
    assert ok.ok and ok.edition_source == "declared" and ok.features == ("pyimport",)


def test_unknown_missing_value_and_duplicate_directives():
    r = V.check_policy("#! editon 2026\n")
    assert r.errors[0].code == "WH0030" and "unknown policy directive" in r.errors[0].message
    assert r.errors[0].hint == "did you mean `edition`?"
    assert "needs a value" in V.check_policy("#! edition\n").errors[0].message
    dup = V.check_policy("#! edition 2026\n#! edition 2026\n")
    assert codes(dup, "error") == ["WH0030"] and dup.errors[0].line == 2 and "duplicate" in dup.errors[0].message
    assert V.check_policy("#! whisper >=0.1\n#! whisper >=0.1\n").has("WH0030")
    assert V.check_policy("#! feature pyimport\n#! feature generics\n").features == ("pyimport", "generics")


def test_ordinary_comments_are_ignored_and_empty_source_is_fine():
    for src in ("", "\n\n", "# #! edition 2099\n", "   # note\n", "let s = \"#! edition 2099\"\n"):
        r = V.check_policy(src)
        assert r.ok and r.edition_source == "default" and r.diagnostics == [], repr(src)


def test_crlf_and_unicode_sources():
    r = V.check_policy("#! edition 2026\r\n#! feature pyimport\r\nlet naïve = \"héllo\"\r\n")
    assert r.ok and r.features == ("pyimport",)


def test_non_string_source_is_a_type_error():
    for bad in (None, 5, b"#! edition 2026", ["#!"]):
        with pytest.raises(TypeError) as exc:
            V.check_policy(bad)
        assert "source must be a string" in str(exc.value)


# --------------------------------------------------------------------------- combined behaviour
def test_diagnostics_are_sorted_by_position_and_all_reported_together():
    src = "#! feature wasm_targt\n#! edition 2099\n#! whisper >=9\n#! feature implicit_move, ambient_authority\n"
    r = V.check_policy(src)
    assert [(d.line, d.code) for d in r.diagnostics] == [(1, "WH0010"), (2, "WH0002"), (3, "WH0020"), (4, "WH0013"),
                                                          (4, "WH0014")]
    assert len(r.errors) == 4 and len(r.warnings) == 1 and not r.ok


def test_render_includes_location_code_and_help():
    r = V.check_policy("#! feature wasm_targt\n")
    text = r.render("main.wh")
    assert text == ("main.wh:1:12: error[WH0010]: unknown feature `wasm_targt`\n  = help: did you mean `wasm_target`?")
    assert V.Diagnostic("WH0099", "error", "plain").render("x.wh") == "x.wh: error[WH0099]: plain"
    assert r.diagnostics[0].to_dict() == {"code": "WH0010", "severity": "error", "message": "unknown feature `wasm_targt`",
                                          "hint": "did you mean `wasm_target`?", "line": 1, "column": 12, "length": 10}


def test_require_policy_raises_with_every_error_rendered():
    with pytest.raises(V.PolicyError) as exc:
        V.require_policy("#! edition 2099\n#! feature nope\n", path="app.wh")
    text = str(exc.value)
    assert "app.wh:1:1: error[WH0002]" in text and "app.wh:2:" in text and "WH0010" in text
    assert exc.value.code == "INVALID_LANGUAGE_POLICY" and len(exc.value.result.errors) == 2
    assert V.require_policy(HEADER, channel="nightly").ok


def test_has_helper_and_result_properties():
    r = V.check_policy("#! feature pyimport\n")
    assert r.has("WH0012") and not r.has("WH0010") and r.toolchain == V.TOOLCHAIN_VERSION and r.requirement is None


def test_invalid_channel_is_rejected():
    for bad in ("beta", "", None, "NIGHTLY"):
        with pytest.raises(ValueError) as exc:
            V.check_policy("", channel=bad)
        assert "channel must be one of ('stable', 'nightly')" in str(exc.value) and repr(bad) in str(exc.value)


# --------------------------------------------------------------------------- manifest mapping
def test_manifest_mapping_policy():
    r = V.check_mapping({"edition": 2026, "whisper": ">=0.1", "features": ["pyimport", "wasm_target"], "channel": "nightly"})
    assert r.ok and r.features == ("pyimport", "wasm_target") and r.channel == "nightly" and r.edition_source == "declared"
    assert codes(r, "warning") == ["WH0012"] and r.diagnostics[0].line is None
    assert "x: error" not in V.check_mapping({"edition": 3000}).render("whisper.toml")
    assert V.check_mapping({"edition": 3000}).render("whisper.toml").startswith("whisper.toml: error[WH0002]")


def test_manifest_channel_override_and_errors():
    m = {"features": ["wasm_target"]}
    assert V.check_mapping(m).has("WH0011")
    assert V.check_mapping(m, channel="nightly").ok
    assert V.check_mapping({"features": ["wasm_target"], "channel": "nightly"}, channel="stable").has("WH0011")
    r = V.check_mapping({"editon": 2026, "features": "pyimport"})
    assert codes(r, "error") == ["WH0017", "WH0030"] or sorted(codes(r, "error")) == ["WH0017", "WH0030"]
    assert V.check_mapping({"edition": True}).has("WH0001") and V.check_mapping({"edition": 2026.5}).has("WH0001")
    assert V.check_mapping({"edition": "2026"}).ok and V.check_mapping({"edition": 2026}).ok
    assert V.check_mapping({"whisper": 5}).has("WH0021")
    with pytest.raises(TypeError):
        V.check_mapping([("edition", 2026)])
    assert V.check_mapping({}).ok and V.check_mapping({}).edition_source == "default"


# --------------------------------------------------------------------------- CLI
def test_cli_file_check_and_exit_codes(tmp_path, capsys):
    good = tmp_path / "good.wh"
    good.write_text(HEADER, encoding="utf-8")
    assert V.main(["--channel", "nightly", str(good)]) == 0
    assert "edition 2026 (declared); features: wasm_target" in capsys.readouterr().out
    assert V.main([str(good)]) == 1
    captured = capsys.readouterr()
    assert "error[WH0011]" in captured.err and "features: none" in captured.out
    assert V.main(["--channel", "beta", str(good)]) == 2 and V.main(["--channel"]) == 2 and V.main(["a", "b"]) == 2
    plain = tmp_path / "plain.wh"
    plain.write_text("let x = 1\n", encoding="utf-8")
    assert V.main([str(plain)]) == 0 and "edition 2026 (default)" in capsys.readouterr().out


def test_self_check_prints_the_token(capsys):
    assert V.main([]) == 0
    assert V.PASS_TOKEN in capsys.readouterr().out and V.PASS_TOKEN == "WHISP-004 PASS"


if __name__ == "__main__":
    rc = pytest.main([__file__, "-q", "-p", "no:cacheprovider"])
    if rc == 0:
        print("WHISP-004_VERSION_POLICY_OK")
    raise SystemExit(rc)
