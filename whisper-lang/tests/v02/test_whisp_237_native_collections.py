import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.codegen.native_collections import (
    emit_rust_for_each,
    emit_rust_len,
    emit_rust_list,
    emit_rust_map,
    emit_rust_push,
    emit_rust_set,
)


def test_native_collections_codegen():
    v = emit_rust_list("i64", "nums", ["1", "2"])
    assert "Vec<i64>" in v and "vec![1, 2]" in v
    assert emit_rust_push("nums", "3") == "nums.push(3);"
    assert emit_rust_len("nums") == "nums.len()"

    m = emit_rust_map("String", "i64", "counts")
    assert "HashMap<String, i64>" in m

    s = emit_rust_set("String", "seen")
    assert "HashSet<String>" in s

    loop = emit_rust_for_each("n", "nums", ['println!("{}", n);'])
    assert "for n in &nums" in loop


if __name__ == "__main__":
    test_native_collections_codegen()
    print("WHISP-237_PASS")
