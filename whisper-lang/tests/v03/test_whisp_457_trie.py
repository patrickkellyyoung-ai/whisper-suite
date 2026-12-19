"""Real trie dictionary state, Unicode prefixes, deletion and nonrecursive long keys."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import random
import pytest
from whisper_lang.stdlib.trie_lib import Trie
from whisper_lang.vm.values import Int, Str


def test_upsert_payloads_none_empty_keys_and_longest_prefix():
    trie = Trie({"": "root", "car": None, "cart": {"id": 7}})
    assert len(trie) == 3 and trie.contains("car") and not trie.contains("ca")
    assert trie.get("car") is None
    assert not trie.insert(Str("car"), "updated") and len(trie) == 3
    assert trie.get("car") == "updated"
    assert trie.longest_prefix("cartwheel") == ("cart", {"id": 7})
    assert trie.longest_prefix("unknown") == ("", "root")
    assert trie.get("missing", "default") == "default"
    with pytest.raises(KeyError):
        trie.get("missing")


def test_sorted_unicode_autocomplete_counts_and_limits():
    trie = Trie(["cat", "car", "cart", "dog", "\u4e2d", "\u4e2d\u6587", "\U0001f600a"])
    assert trie.autocomplete("ca") == ["car", "cart", "cat"]
    assert trie.autocomplete(Str("\u4e2d"), Int(1)) == ["\u4e2d"]
    assert trie.prefix_count("\u4e2d") == 2 and trie.prefix_count("missing") == 0
    assert trie.autocomplete("", 0) == []
    assert trie.autocomplete("\U0001f600") == ["\U0001f600a"]


def test_remove_preserves_descendants_and_prunes_only_dead_branches():
    trie = Trie(["car", "cart", "cat"])
    assert trie.remove("car")
    assert not trie.contains("car") and trie.contains("cart")
    assert trie.prefix_count("ca") == 2 and len(trie) == 2
    assert not trie.remove("car") and not trie.remove("missing")
    assert trie.remove("cart") and trie.autocomplete("ca") == ["cat"]
    assert trie.remove("cat") and len(trie) == 0 and trie._root.children == {}
    assert trie.insert("") and trie.remove("") and len(trie) == 0


def test_random_dictionary_mutations_match_plain_reference():
    rng, trie, reference = random.Random(457), Trie(), {}
    for i in range(300):
        key = "".join(rng.choice("abcd") for _ in range(rng.randrange(7)))
        if rng.randrange(3):
            assert trie.insert(key, i) == (key not in reference)
            reference[key] = i
        else:
            assert trie.remove(key) == (key in reference)
            reference.pop(key, None)
        prefix = key[:2]
        expected = sorted((word, value) for word, value in reference.items() if word.startswith(prefix))
        assert trie.items(prefix) == expected and trie.prefix_count(prefix) == len(expected)
        assert len(trie) == len(reference)


def test_long_keys_do_not_hit_python_recursion_limit_and_invalid_inputs_raise():
    key = "x" * 3000
    trie = Trie({key: 7})
    assert trie.autocomplete("x") == [key] and trie.longest_prefix(key + "z") == (key, 7)
    assert trie.remove(key) and len(trie) == 0
    for value in (None, 7, b"key"):
        with pytest.raises(TypeError):
            trie.insert(value)
        with pytest.raises(TypeError):
            trie.autocomplete(value)
    for limit in (True, -1, 1.5):
        with pytest.raises(ValueError):
            trie.autocomplete("", limit)


def test_standalone_whisper_source_constructs_and_queries_trie():
    from whisper_lang.vm.interpreter import run_source
    assert run_source('''
fn main():
    import trie
    let words = trie.Trie(["car", "cat", "cart"])
    words.insert("carbon")
    return len(words.autocomplete("car"))
''') == 3
