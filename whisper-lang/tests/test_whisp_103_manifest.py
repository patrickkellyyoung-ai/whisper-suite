"""WHISP-103 acceptance: invalid manifests rejected; lockfiles round-trip deterministically."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.pkg.manifest import (  # noqa: E402
    Manifest,
    ManifestError,
    ResolutionError,
    parse_lockfile,
    parse_manifest,
    parse_semver,
    semver_key,
    render_lockfile,
    resolve_dependencies,
    satisfies,
    verify_lockfile,
    write_lockfile,
)

GOOD = """
[package]
name = "demo-app"
version = "1.2.3"
entry = "src/main.wh"
kind = "console"

[targets]
test = "tests/test_main.wh"

[dependencies]
mathx = "^1.2.0"
textlib = "~0.3.1"
"""


def test_parse_valid_manifest():
    m = parse_manifest(GOOD)
    assert m.name == "demo-app" and m.version == "1.2.3" and m.kind == "console"
    assert m.targets == {"test": "tests/test_main.wh"}
    assert m.dependencies == {"mathx": "^1.2.0", "textlib": "~0.3.1"}


@pytest.mark.parametrize("mutate", [
    ('name = "demo-app"', 'name = "Bad Name"'),
    ('version = "1.2.3"', 'version = "1.2"'),
    ('version = "1.2.3"', 'version = "v1.2.3"'),
    ('entry = "src/main.wh"', 'entry = "src/main.py"'),
    ('kind = "console"', 'kind = "weird"'),
    ('mathx = "^1.2.0"', 'mathx = ">>1"'),
    ('mathx = "^1.2.0"', 'BadDep = "^1"'),
])
def test_invalid_manifests_rejected(mutate):
    bad = GOOD.replace(*mutate)
    with pytest.raises(ManifestError) as ei:
        parse_manifest(bad)
    assert ei.value.problems


def test_semver_and_specs():
    assert semver_key("1.0.0-alpha") < semver_key("1.0.0")
    assert parse_semver("1.2.3-rc.1+build") == ((1, 2, 3), ((1, 0, "rc"), (0, 1, "")))
    assert satisfies("1.9.9", "^1.2.0") and not satisfies("2.0.0", "^1.2.0")
    assert satisfies("0.3.9", "~0.3.1") and not satisfies("0.4.0", "~0.3.1")
    assert satisfies("1.0.0", ">=1.0.0, <2.0.0") and not satisfies("2.0.0", ">=1.0.0, <2.0.0")
    assert satisfies("1.2.3", "1.2.3") and not satisfies("1.2.4", "1.2.3")
    assert satisfies("0.0.3", "^0.0.3") and not satisfies("0.0.4", "^0.0.3")


REGISTRY = {
    "mathx": {"1.2.0": {}, "1.9.0": {"textlib": "~0.3.0"}, "2.0.0": {}},
    "textlib": {"0.3.1": {}, "0.3.9": {}, "0.4.0": {}},
}


def test_resolve_picks_highest_satisfying_transitively():
    manifest = parse_manifest(GOOD)
    locked = resolve_dependencies(manifest, REGISTRY)
    by_name = {p.name: p.version for p in locked}
    assert by_name == {"mathx": "1.9.0", "textlib": "0.3.9"}  # caret/tilde ceilings respected
    assert verify_lockfile(manifest, locked) == []


def test_resolve_missing_and_conflict_errors():
    manifest = Manifest("app", "0.1.0", "main.wh", dependencies={"ghost": "^1.0.0"})
    with pytest.raises(ResolutionError):
        resolve_dependencies(manifest, REGISTRY)
    conflict_reg = {
        "a": {"1.0.0": {"shared": "^1.0.0"}},
        "b": {"1.0.0": {"shared": "^2.0.0"}},
        "shared": {"1.0.0": {}, "2.0.0": {}},
    }
    m2 = Manifest("app", "0.1.0", "main.wh", dependencies={"a": "1.0.0", "b": "1.0.0"})
    with pytest.raises(ResolutionError):
        resolve_dependencies(m2, conflict_reg)


def test_lockfile_round_trip_deterministic_and_drift_detected(tmp_path):
    manifest = parse_manifest(GOOD)
    locked = resolve_dependencies(manifest, REGISTRY)
    text1 = render_lockfile(locked)
    text2 = render_lockfile(resolve_dependencies(manifest, REGISTRY))
    assert text1 == text2  # deterministic bytes
    path = write_lockfile(tmp_path / "whisper.lock", locked)
    reparsed = parse_lockfile(path.read_text(encoding="utf-8"))
    assert [(p.name, p.version) for p in reparsed] == [(p.name, p.version) for p in locked]
    assert verify_lockfile(manifest, reparsed) == []
    # Drift: bump the manifest spec so the locked version no longer satisfies.
    drifted = Manifest(manifest.name, manifest.version, manifest.entry,
                       dependencies={"mathx": "^2.0.0"})
    problems = verify_lockfile(drifted, reparsed)
    assert any("mathx" in p for p in problems)


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: invalid manifests rejected; deterministic lockfile round-trips and drift detected")
        print("WHISP-103 PASS: package manifest (whisper.toml) & lockfile spec")
    raise SystemExit(rc)
