"""WHISP-414 acceptance: allow/block policy decisions and import guard."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.runtime.py_policy import (  # noqa: E402
    ImportBlockedError, ImportPolicy, guarded_import, parse_policy_args,
    policy_from_env, policy_guard,
)


def test_allowlist_prefix_and_wildcard():
    policy = ImportPolicy.allowlist("json", "collections.*")
    assert policy.is_allowed("json") is True
    assert policy.is_allowed("collections.abc") is True
    assert policy.is_allowed("collections") is True
    assert policy.is_allowed("os") is False
    assert policy.is_allowed("jsonx") is False  # prefix must be dotted
    decision = policy.check("os.path")
    assert decision.allowed is False and decision.mode == "allowlist"
    assert policy.check("json").pattern == "json"


def test_blocklist_presets_and_deny_wins():
    policy = ImportPolicy.blocklist()
    assert policy.is_allowed("subprocess") is False
    assert policy.is_allowed("ctypes.util") is False  # ctypes.* pattern
    assert policy.is_allowed("json") is True
    both = ImportPolicy(mode="allowlist", allow=("*",), deny=("os", "os.*"))
    assert both.is_allowed("os") is False  # explicit deny beats '*' allow
    assert both.is_allowed("os.path") is False
    assert both.is_allowed("anything_else") is True


def test_disabled_and_permissive():
    assert ImportPolicy.disabled().is_allowed("json") is False
    assert ImportPolicy.disabled().is_allowed("anything") is False
    assert ImportPolicy.permissive().is_allowed("os") is True
    assert ImportPolicy.safe_stdlib().is_allowed("math") is True
    assert ImportPolicy.safe_stdlib().is_allowed("subprocess") is False
    with pytest.raises(ImportBlockedError) as caught:
        ImportPolicy.disabled().enforce("json")
    assert isinstance(caught.value, PermissionError)
    assert caught.value.module_name == "json"


def test_parse_policy_args():
    policy, rest = parse_policy_args(
        ["--no-pyimport", "run", "app.wh"])
    assert policy.mode == "disabled" and rest == ["run", "app.wh"]

    policy2, rest2 = parse_policy_args(
        ["--py-allow", "json,math", "--py-deny=os", "--py-allow", "re", "x"])
    assert policy2.mode == "allowlist"
    assert policy2.is_allowed("json") and policy2.is_allowed("re")
    assert not policy2.is_allowed("os") and not policy2.is_allowed("sys")
    assert rest2 == ["x"]

    policy3, _ = parse_policy_args(["--py-deny", "socket"])
    assert policy3.mode == "blocklist" and not policy3.is_allowed("socket")
    policy4, rest4 = parse_policy_args(["plain"])
    assert policy4.mode == "permissive" and rest4 == ["plain"]


def test_policy_from_env():
    p = policy_from_env({"WHISPER_PYIMPORT_ALLOW": "json, math",
                         "WHISPER_PYIMPORT_DENY": "os"})
    assert p.mode == "allowlist" and p.is_allowed("math") and not p.is_allowed("os")
    assert policy_from_env({"WHISPER_NO_PYIMPORT": "1"}).mode == "disabled"
    assert policy_from_env({}).mode == "permissive"


def test_guarded_import_and_hook(tmp_path, monkeypatch):
    (tmp_path / "allowedmod414.py").write_text("VALUE = 1\n", encoding="utf-8")
    (tmp_path / "blockedmod414.py").write_text("VALUE = 2\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    for name in ("allowedmod414", "blockedmod414"):
        sys.modules.pop(name, None)

    policy = ImportPolicy(mode="allowlist", allow=("allowedmod414",))
    assert guarded_import("allowedmod414", policy).VALUE == 1
    with pytest.raises(ImportBlockedError):
        guarded_import("blockedmod414", policy)

    # The meta_path guard blocks a plain import statement too.
    sys.modules.pop("blockedmod414", None)
    with policy_guard(policy):
        with pytest.raises(ImportBlockedError):
            __import__("blockedmod414")
    assert all("py_policy" not in repr(f) for f in sys.meta_path)  # finder removed


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: allow/block/disabled decisions, CLI flags parsed, import hook enforced")
        print("WHISP-414 PASS: allowlist/blocklist security policy for `pyimport` (`--no-pyimport`)")
    raise SystemExit(rc)
