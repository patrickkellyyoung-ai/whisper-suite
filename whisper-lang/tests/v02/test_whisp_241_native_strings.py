import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.codegen.native_strings import emit_format_interpolation, emit_string_method


def test_native_strings_codegen():
    assert emit_string_method("s", "trim") == "s.trim().to_string()"
    assert emit_string_method("s", "to_upper") == "s.to_uppercase()"
    assert emit_string_method("s", "to_lower") == "s.to_lowercase()"
    assert emit_string_method("s", "contains", ['"wh"']) == 's.contains("wh")'
    assert emit_string_method("s", "replace", ['"a"', '"b"']) == 's.replace("a", "b")'
    assert "collect::<Vec<String>>()" in emit_string_method("s", "split", ['","'])

    fmt = emit_format_interpolation("hello {name}, v{ver}")
    assert fmt == 'format!("hello {}, v{}", name, ver)'


if __name__ == "__main__":
    test_native_strings_codegen()
    print("WHISP-241_PASS")
