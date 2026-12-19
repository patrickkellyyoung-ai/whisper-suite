"""Check ordered, non-HTML reasoning spans for actual chat message shapes."""
from think_ui import reasoning_spans


def test_multiple_blocks_keep_text_order_and_plain_content():
    parts = reasoning_spans("Before<THINK>first\n<script>x</script></think>answer<think>second</think>!")
    assert parts == [
        {"reasoning": False, "text": "Before"},
        {"reasoning": True, "text": "first\n<script>x</script>"},
        {"reasoning": False, "text": "answer"},
        {"reasoning": True, "text": "second"},
        {"reasoning": False, "text": "!"},
    ]


def test_unclosed_and_nested_sections_do_not_leak_into_answer():
    parts = reasoning_spans("answer </think><think>inner <think>more</think> still reasoning")
    assert parts == [
        {"reasoning": False, "text": "answer </think>"},
        {"reasoning": True, "text": "inner more still reasoning"},
    ]


def test_empty_reasoning_does_not_create_empty_disclosures():
    assert reasoning_spans("a<think></think>b") == [{"reasoning": False, "text": "ab"}]
    assert reasoning_spans("") == []
