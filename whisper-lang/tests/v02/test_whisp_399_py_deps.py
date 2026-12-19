"""WHISP-399 acceptance: whisper pkg py-add / [python-dependencies].

Run: python tests/v02/test_whisp_399_py_deps.py
"""
from __future__ import annotations

import contextlib
import io
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.pkg.py_deps import (  # noqa: E402
    PyDepsError, add_python_dependency, list_python_dependencies,
    normalize_name, parse_requirement, remove_python_dependency,
)
from whisper_lang.pkg.py_deps import main as cli_main  # noqa: E402

MANIFEST = (
    '[package]\nname = "demo"\nversion = "0.1.0"\nentry = "main.wh"\n'
    '\n[dependencies]\nwhisper-std = "^0.1.0"\n\n# keep me\n[targets]\napp = "main.wh"\n'
)


def project(td, manifest=MANIFEST):
    root = Path(td)
    (root / "whisper.toml").write_text(manifest, encoding="utf-8")
    return root


def test_parse_requirement_forms():
    r = parse_requirement("requests>=2.28,<3")
    assert (r.name, r.specifier, r.extras) == ("requests", ">=2.28,<3", ())
    r = parse_requirement("Requests_Package[Security,socks] == 2.* ; python_version >= '3.9'")
    assert r.name == "requests-package" and r.extras == ("security", "socks")
    assert r.specifier == "==2.*" and r.marker == "python_version >= '3.9'"
    r = parse_requirement("mypkg @ https://example.com/mypkg-1.0.tar.gz")
    assert r.url.startswith("https://") and r.specifier == ""
    r = parse_requirement("plain")
    assert r.specifier == "" and str(r) == "plain"
    assert normalize_name("Foo_Bar.Baz") == "foo-bar-baz"


def test_parse_requirement_rejects_garbage():
    for bad in ("", "  ", "--extra-index-url https://evil", "-e git+https://x",
                "na me", "name===", "name >=", "name[]", "name[bad space]",
                "name @ notaurl", "name; ", "../path", "name>>1"):
        try:
            parse_requirement(bad)
        except PyDepsError:
            pass
        else:
            raise AssertionError(f"expected PyDepsError for {bad!r}")


def test_add_list_roundtrip_and_replace():
    with tempfile.TemporaryDirectory() as td:
        root = project(td)
        assert list_python_dependencies(root) == []
        add_python_dependency(root, "requests>=2.28,<3")
        add_python_dependency(root, "numpy")
        got = {r.name: str(r) for r in list_python_dependencies(root)}
        assert got == {"requests": "requests>=2.28,<3", "numpy": "numpy"}, got
        # replace by normalized name (case/underscore-insensitive)
        add_python_dependency(root, "Requests>=2.30")
        reqs = list_python_dependencies(root)
        assert len(reqs) == 2 and [r for r in reqs if r.name == "requests"][0].specifier == ">=2.30"
        text = (root / "whisper.toml").read_text(encoding="utf-8")
        assert "[python-dependencies]" in text
        # rest of manifest preserved verbatim
        assert '[package]\nname = "demo"' in text
        assert 'whisper-std = "^0.1.0"' in text
        assert "# keep me" in text and '[targets]\napp = "main.wh"' in text


def test_add_with_extras_roundtrip():
    with tempfile.TemporaryDirectory() as td:
        root = project(td)
        add_python_dependency(root, "requests[security,socks]>=2.28")
        reqs = list_python_dependencies(root)
        assert len(reqs) == 1 and reqs[0].extras == ("security", "socks")
        assert str(reqs[0]) == "requests[security,socks]>=2.28"
        text = (root / "whisper.toml").read_text(encoding="utf-8")
        assert '"requests[security,socks]"' in text  # quoted TOML key


def test_remove_and_missing():
    with tempfile.TemporaryDirectory() as td:
        root = project(td)
        add_python_dependency(root, "numpy>=1.26")
        add_python_dependency(root, "scipy")
        removed = remove_python_dependency(root, "NumPy")
        assert removed.name == "numpy"
        assert [r.name for r in list_python_dependencies(root)] == ["scipy"]
        try:
            remove_python_dependency(root, "numpy")
        except PyDepsError:
            pass
        else:
            raise AssertionError("expected PyDepsError removing absent dep")


def test_existing_dict_style_section_edited():
    manifest = MANIFEST + '\n[python-dependencies]\noldpkg = ">=1.0"\n'
    with tempfile.TemporaryDirectory() as td:
        root = project(td, manifest)
        assert [r.name for r in list_python_dependencies(root)] == ["oldpkg"]
        add_python_dependency(root, "newpkg==2.0")
        names = {r.name for r in list_python_dependencies(root)}
        assert names == {"oldpkg", "newpkg"}


def test_toplevel_list_key_normalizes():
    manifest = 'python-dependencies = ["top>=1"]\n' + MANIFEST
    with tempfile.TemporaryDirectory() as td:
        root = project(td, manifest)
        assert [r.name for r in list_python_dependencies(root)] == ["top"]
        add_python_dependency(root, "second")
        text = (root / "whisper.toml").read_text(encoding="utf-8")
        assert "python-dependencies = [" not in text
        assert "[python-dependencies]" in text
        assert {r.name for r in list_python_dependencies(root)} == {"top", "second"}


def test_marker_refused_loudly():
    with tempfile.TemporaryDirectory() as td:
        root = project(td)
        try:
            add_python_dependency(root, "x; python_version < '3.9'")
        except PyDepsError as e:
            assert "marker" in str(e)
        else:
            raise AssertionError("expected marker refusal")


def test_missing_and_bad_manifest():
    with tempfile.TemporaryDirectory() as td:
        try:
            list_python_dependencies(Path(td) / "nope")
        except PyDepsError:
            pass
        else:
            raise AssertionError("expected PyDepsError for missing manifest")
        root = project(td, manifest="[package\nbad toml = =")
        try:
            list_python_dependencies(root)
        except PyDepsError:
            pass
        else:
            raise AssertionError("expected PyDepsError for bad TOML")


def test_cli_main():
    with tempfile.TemporaryDirectory() as td:
        root = project(td)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            assert cli_main(["py-add", str(root), "flask>=3", "click"]) == 0
        assert "flask>=3" in out.getvalue() and "click" in out.getvalue()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            assert cli_main(["py-list", str(root)]) == 0
        assert "flask>=3" in out.getvalue()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            assert cli_main(["py-remove", str(root), "flask"]) == 0
        assert [r.name for r in list_python_dependencies(root)] == ["click"]
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            assert cli_main(["py-add", str(root), "--evil"]) == 1
        assert cli_main([]) == 2


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-399 PASS: py deps ({len(tests)} tests) - add/list/remove [python-dependencies]")
    print("WHISP399_PY_DEPS_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
