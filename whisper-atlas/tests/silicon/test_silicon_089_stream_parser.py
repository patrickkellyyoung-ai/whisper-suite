"""SILICON-089: Reasoning & tool-call stream parser.

Validates the StreamParser with reasoning and tool-call blocks.
"""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Load stream_parser directly by file path: the atlas.silicon package
# __init__ imports nvrtc_driver (torch), which is not available in the
# stdlib-only runner. stream_parser itself is pure stdlib.
_SP = ROOT / "atlas" / "silicon" / "stream_parser.py"
_spec = importlib.util.spec_from_file_location("stream_parser", _SP)
_stream_parser = importlib.util.module_from_spec(_spec)
sys.modules["stream_parser"] = _stream_parser
_spec.loader.exec_module(_stream_parser)
StreamParser = _stream_parser.StreamParser
parse_stream = _stream_parser.parse_stream
extract_thinking = _stream_parser.extract_thinking
extract_tool_calls = _stream_parser.extract_tool_calls


def test_parse_complete_string():
    """Test parsing a complete string with think and tool blocks."""
    text = "Hello <think>Let me think...</think> world <tool_call>{\"name\": \"search\"}</tool_call> done"
    chunks = parse_stream(text)
    assert len(chunks) == 5
    assert chunks[0].kind == "text" and chunks[0].content == "Hello "
    assert chunks[1].kind == "think" and chunks[1].content == "Let me think..."
    assert chunks[2].kind == "text" and chunks[2].content == " world "
    assert chunks[3].kind == "tool_call" and "search" in chunks[3].content
    assert chunks[4].kind == "text" and chunks[4].content == " done"


def test_extract_thinking():
    """Test extracting thinking blocks."""
    text = "Before <think>reasoning here</think> after"
    thinking = extract_thinking(text)
    assert thinking == ["reasoning here"]


def test_extract_tool_calls():
    """Test extracting tool calls."""
    text = "Call <tool_call>{\"name\": \"calc\"}</tool_call> now"
    tools = extract_tool_calls(text)
    assert len(tools) == 1
    assert "calc" in tools[0]


def test_incremental_feed():
    """Test incremental feeding with split tags."""
    parser = StreamParser()
    all_chunks = []
    for token in ["Hel", "lo <thi", "nk>reason", "ing</think>", " world"]:
        all_chunks.extend(parser.feed(token))
    all_chunks.extend(parser.flush())

    think_contents = [c.content for c in all_chunks if c.kind == "think"]
    assert think_contents == ["reasoning"]


def test_no_tags():
    """Test plain text without tags."""
    chunks = parse_stream("Just plain text")
    assert len(chunks) == 1
    assert chunks[0].kind == "text"
    assert chunks[0].content == "Just plain text"


if __name__ == "__main__":
    test_parse_complete_string()
    test_extract_thinking()
    test_extract_tool_calls()
    test_incremental_feed()
    test_no_tags()
    print("SILICON-089 PASS: Stream parser verified")
    print("SILICON089_STREAM_PARSER_OK")
