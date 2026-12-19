"""Semver boundary conformance and lock determinism across real processes."""

import hashlib
import os
from pathlib import Path
import random
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from whisper_lang.pkg.manifest import (
    Manifest, parse_lockfile, parse_semver, render_lockfile,
    resolve_dependencies, satisfies, semver_key, verify_lockfile,
)


def test_official_prerelease_precedence_and_build_metadata():
    ordered = ["1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta", "1.0.0-beta",
               "1.0.0-beta.2", "1.0.0-beta.11", "1.0.0-rc.1", "1.0.0", "1.1.0"]
    shuffled = ordered.copy()
    random.Random(676).shuffle(shuffled)
    assert sorted(shuffled, key=semver_key) == ordered
    assert semver_key("1.0.0+build.001") == semver_key("1.0.0+other")


@pytest.mark.parametrize("version,spec,expected", [
    ("0.2.9", "^0.2.3", True), ("0.3.0", "^0.2.3", False),
    ("0.2.2", "^0.2.3", False), ("0.0.4", "^0.0.3", False),
    ("1.3.0", "~1.2.3", False), ("1.2.99", "~1.2.3", True),
    ("1.2.3", ">1.2.3", False), ("1.2.4", ">1.2.3", True),
    ("1.2.3", "!=1.2.3", False), ("1.2.4", "!=1.2.3", True),
    ("1.0.0-rc.1", ">=1.0.0", False), ("1.0.0+build", "=1.0.0", True),
    ("1.5.0", ">=1.0.0, <2.0.0, !=1.5.0", False),
])
def test_semver_operator_boundaries(version, spec, expected):
    assert satisfies(version, spec) is expected


@pytest.mark.parametrize("version", [
    "01.0.0", "1.01.0", "1.0.01", "1.0.0-alpha.01",
    "1.0.0-", "1.0.0-alpha..1", "1.0.0+", "v1.0.0",
])
def test_invalid_semver_does_not_get_a_precedence_key(version):
    with pytest.raises(ValueError, match="semver"):
        parse_semver(version)
    with pytest.raises(ValueError, match="semver"):
        semver_key(version)


def test_equal_precedence_versions_have_deterministic_resolution():
    manifest = Manifest("app", "1.0.0", "main.wh", dependencies={"core": "^1.0.0"})
    versions = ["1.0.0+aaa", "1.0.0+zzz"]
    outputs = []
    for order in (versions, list(reversed(versions))):
        locked = resolve_dependencies(manifest, {"core": {version: {} for version in order}})
        assert [(package.name, package.version) for package in locked] == [("core", "1.0.0+zzz")]
        outputs.append(render_lockfile(locked))
    assert outputs[0] == outputs[1]


@pytest.mark.parametrize("seed", range(12))
def test_seeded_registry_order_and_independent_numeric_oracle(seed):
    rng = random.Random(seed)
    versions = {(rng.randrange(1, 3), rng.randrange(0, 6), rng.randrange(0, 10))
                for _ in range(30)}
    versions.add((1, 2, 0))
    expected = ".".join(map(str, max(version for version in versions
                                    if (1, 2, 0) <= version < (2, 0, 0))))
    ordered = list(versions)
    rng.shuffle(ordered)
    registry = {"core": {".".join(map(str, version)): {"leaf": "^0.2.0"}
                         for version in ordered},
                "leaf": {"0.3.0": {}, "0.2.1": {}, "0.2.9": {}}}
    manifest = Manifest("app", "1.0.0", "main.wh", dependencies={"core": "^1.2.0"})
    locked = resolve_dependencies(manifest, registry)
    assert {package.name: package.version for package in locked} == {"core": expected, "leaf": "0.2.9"}
    assert verify_lockfile(manifest, locked) == []
    text = render_lockfile(locked)
    assert render_lockfile(parse_lockfile(text)) == text
    assert verify_lockfile(manifest, parse_lockfile(text)) == []


def test_real_process_hash_seed_and_registry_order_determinism():
    script = (
        "from whisper_lang.pkg.manifest import Manifest, resolve_dependencies, render_lockfile\n"
        "registry={'core':{v:{'leaf':'^0.2.0'} for v in set(['1.2.0+zzz','1.2.0+aaa','1.1.0'])},"
        "'leaf':{v:{} for v in set(['0.2.1','0.2.9','0.3.0'])}}\n"
        "manifest=Manifest('app','1.0.0','main.wh',dependencies={'core':'^1.0.0'})\n"
        "print(render_lockfile(resolve_dependencies(manifest,registry)),end='')\n"
    )
    outputs = []
    for seed in ("1", "7", "31", "676"):
        env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONIOENCODING="utf-8")
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), env.get("PYTHONPATH")]))
        result = subprocess.run([sys.executable, "-c", script], env=env,
                                capture_output=True, timeout=10)
        assert result.returncode == 0, result.stderr.decode()
        outputs.append(result.stdout)
    assert len({hashlib.sha256(output).hexdigest() for output in outputs}) == 1
    locked = parse_lockfile(outputs[0].decode())
    assert {package.name: package.version for package in locked} == {"core": "1.2.0+zzz", "leaf": "0.2.9"}


def main() -> int:
    result = pytest.main([str(Path(__file__).resolve()), "-q"])
    if result == 0:
        print("WHISP676_SEMVER_QA_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
