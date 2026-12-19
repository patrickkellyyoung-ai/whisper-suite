"""Executable header parsing and existing packager interoperability tests."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.tools.userscript import UserscriptMetadata, package_userscript
from whisper_lang.tools.userscript_meta import MetadataError, parse_userscript_file, parse_userscript_header


def test_existing_packager_round_trip():
    original = UserscriptMetadata(
        name="A real tool", version="2.3", description="Read tables",
        matches=["https://example.org/*", "http://localhost/*"],
        grants=["GM_getValue", "GM_setValue"],
    )
    source = package_userscript("", original, js_body="console.log(42);")
    assert parse_userscript_header(source).to_metadata() == original


def test_unknown_localized_repeatable_and_flag_fields():
    parsed = parse_userscript_header(
        "\ufeff// preamble\r\n// ==UserScript==\r\n"
        "// @name  Tool\r\n// @name:fr Outil\r\n// @include a*\r\n"
        "// @include b*\r\n// @noframes\r\n// @custom a value with spaces\r\n"
        "// ==/UserScript==\r\nconsole.log('// @grant GM_deleteValue');"
    )
    assert parsed.get_all("include") == ("a*", "b*")
    assert parsed.get("name:fr") == "Outil"
    assert parsed.get("custom") == "a value with spaces"
    assert parsed.get("noframes", "absent") == ""
    assert parsed.to_metadata().grants == []
    assert parsed.to_metadata().matches == []
    with pytest.raises(MetadataError, match="get_all"):
        parsed.get("include")


@pytest.mark.parametrize("source", [
    "", "// @name Tool",
    "console.log(1);\n// ==UserScript==\n// @name Tool\n// ==/UserScript==",
    "// ==/UserScript==",
    "// ==UserScript==\n// @name Tool",
    "// ==UserScript==\n// @match https://*/*\n// ==/UserScript==",
    "// ==UserScript==\n// @name Tool\n// @name Other\n// ==/UserScript==",
    "// ==UserScript==\n// @name Tool\n// @grant\n// ==/UserScript==",
    "// ==UserScript==\n// @name Tool\n// @?bad value\n// ==/UserScript==",
    "// ==UserScript==\n// @name Tool\nalert(1);\n// ==/UserScript==",
    "// ==UserScript==\n// @name Tool\n// ==UserScript==\n// ==/UserScript==",
    "// ==UserScript==\n// @name Tool\n// ==/UserScript==\n// ==UserScript==",
])
def test_malformed_headers_fail_explicitly(source):
    with pytest.raises(MetadataError):
        parse_userscript_header(source)


def test_real_file_and_module_cli(tmp_path):
    path = tmp_path / "actual.user.js"
    path.write_text("// ==UserScript==\n// @name Tool\n// ==/UserScript==\nthrow Error('not executed');", encoding="utf-8")
    assert parse_userscript_file(path).get("name") == "Tool"
    run = subprocess.run(
        [sys.executable, "-m", "whisper_lang.tools.userscript_meta", str(path)],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    assert '["name", "Tool"]' in run.stdout
    with pytest.raises(FileNotFoundError):
        parse_userscript_file(tmp_path / "missing.user.js")


def main():
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("WHISP-524 PASS")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
