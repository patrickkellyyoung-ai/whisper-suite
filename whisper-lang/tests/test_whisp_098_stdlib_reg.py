from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.sema.module_resolver import ModuleResolver
from whisper_lang.stdlib.registry import StdlibRegistry
from whisper_lang.vm.interpreter import run_source


def test_registry_imports_and_calls_all_stdlib_modules_from_whisper_source():
    source = '''
fn main():
    import assert as assertions
    import atlas
    import collections
    import crypto
    import data_formats
    import fs
    import http
    import json
    import math
    import os
    import strings
    import time
    from strings import char_count
    assertions.assert_eq(char_count("abc"), 3)
    let xs = collections.List([4])
    xs.append(5)
    let parsed = json.json_parse("[1,2]")
    let csv = data_formats.csv_parse("name\\nopal")
    let opts = os.parse_flags([], [])
    let duration = time.Duration.millis(2)
    let client = atlas.connect("http://localhost:9")
    let response = http.HttpError("offline", "expected")
    return math.sqrt(81) + crypto.sha256_hex("x").__len__() + strings.char_count(fs.path_join("a", "b")) + xs.pop() + xs.pop() + len(parsed.value.items) + len(csv.value.items) + len(opts.positionals) + duration.total_millis() + len(client.base_url) + len(response.code)
'''
    # This both proves language-level imports execute, and exercises each module's
    # registered public namespace without network or persistent filesystem effects.
    result = run_source(source)
    assert result == 9 + 64 + 3 + 9 + 2 + 1 + 0 + 2 + len("http://localhost:9") + 7

    registry = StdlibRegistry()
    assert "parse_flags" in registry.exports("os")
    assert "path_join" in registry.exports("fs")
    assert "connect" in registry.exports("atlas")
    assert "List" in registry.exports("collections")

    root = Path(__file__).parent
    entry = root / "whisp098_entry.wh"
    try:
        entry.write_text("import math\nlet x = 1\n", encoding="utf-8")
        resolver = ModuleResolver([root])
        assert resolver.build_dependency_order("whisp098_entry") == ["math", "whisp098_entry"]
    finally:
        entry.unlink(missing_ok=True)
    print("WHISP-098 PASS")


if __name__ == "__main__":
    test_registry_imports_and_calls_all_stdlib_modules_from_whisper_source()
    print("WHISP-098 PASS")
