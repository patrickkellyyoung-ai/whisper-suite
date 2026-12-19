"""Tests for the MCP media renderer (APEX2-063)."""

import base64
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mcp_media_render as mr  # noqa: E402

PNG_1PX = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16).decode()
WAV_BYTES = base64.b64encode(b"RIFF\x00\x00\x00\x00WAVEfmt ").decode()


def test_text_block_is_escaped():
    e = mr.render_block({"type": "text", "text": "<script>x & y</script>"})
    assert e.kind == "text"
    assert "<script>" not in e.html
    assert "&lt;script&gt;x &amp; y&lt;/script&gt;" in e.html


def test_text_block_truncates_over_limit():
    e = mr.render_block({"type": "text", "text": "a" * 50}, max_text_chars=10)
    assert e.truncated is True
    assert "truncated at 10 characters" in e.html
    assert "a" * 10 in e.html
    assert "a" * 11 not in e.html


def test_text_block_within_limit_not_truncated():
    e = mr.render_block({"type": "text", "text": "short"}, max_text_chars=100)
    assert e.truncated is False


def test_text_block_without_string_is_notice():
    e = mr.render_block({"type": "text", "text": 5})
    assert e.kind == "notice"


def test_png_image_renders_data_uri():
    e = mr.render_block({"type": "image", "mimeType": "image/png", "data": PNG_1PX})
    assert e.kind == "image"
    assert e.html.startswith('<img class="mcp-image"')
    assert "data:image/png;base64," in e.html


def test_svg_image_is_refused():
    e = mr.render_block({"type": "image", "mimeType": "image/svg+xml", "data": PNG_1PX})
    assert e.kind == "notice"
    assert "not displayed" in e.html
    assert "<img" not in e.html


def test_image_with_bad_base64_is_notice():
    e = mr.render_block({"type": "image", "mimeType": "image/png", "data": "@@@not-b64@@@"})
    assert e.kind == "notice"
    assert "base64" in e.html


def test_image_missing_data_is_notice():
    e = mr.render_block({"type": "image", "mimeType": "image/png"})
    assert e.kind == "notice"


def test_image_over_size_limit_is_notice():
    e = mr.render_block({"type": "image", "mimeType": "image/png", "data": PNG_1PX},
                        max_media_bytes=4)
    assert e.kind == "notice"
    assert "byte limit" in e.html


def test_audio_wav_renders_audio_tag():
    e = mr.render_block({"type": "audio", "mimeType": "audio/wav", "data": WAV_BYTES})
    assert e.kind == "audio"
    assert e.html.startswith('<audio class="mcp-audio"')


def test_audio_disallowed_type_is_notice():
    e = mr.render_block({"type": "audio", "mimeType": "audio/flac", "data": WAV_BYTES})
    assert e.kind == "notice"


def test_resource_text_is_rendered_with_uri():
    e = mr.render_block({"type": "resource", "resource": {
        "uri": "file:///notes.md", "text": "# hi"}})
    assert e.kind == "text"
    assert "file:///notes.md" in e.html
    assert "# hi" in e.html


def test_resource_blob_becomes_file_reference_with_size():
    raw = b"\x00\x01\x02\x03"
    blob = base64.b64encode(raw).decode()
    e = mr.render_block({"type": "resource", "resource": {
        "uri": "mem://x.bin", "mimeType": "application/octet-stream", "blob": blob}})
    assert e.kind == "file"
    assert "4 bytes" in e.html


def test_resource_blob_bad_base64_is_notice():
    e = mr.render_block({"type": "resource", "resource": {"uri": "u", "blob": "%%%"}})
    assert e.kind == "notice"


def test_resource_without_content_is_notice():
    e = mr.render_block({"type": "resource", "resource": {"uri": "u"}})
    assert e.kind == "notice"


def test_resource_uri_is_escaped():
    e = mr.render_block({"type": "resource", "resource": {
        "uri": "<b>", "text": "t"}})
    assert "<b>" not in e.html.split("<pre")[0]


def test_unknown_block_type_is_visible_notice():
    e = mr.render_block({"type": "hologram"})
    assert e.kind == "notice"
    assert "hologram" in e.html


def test_non_object_block_is_notice():
    e = mr.render_block("just a string")
    assert e.kind == "notice"


def test_result_renders_each_block_in_order():
    entries = mr.render_tool_result({"content": [
        {"type": "text", "text": "one"},
        {"type": "image", "mimeType": "image/png", "data": PNG_1PX},
        {"type": "text", "text": "two"},
    ]})
    assert [e.kind for e in entries] == ["text", "image", "text"]


def test_error_result_prepends_notice():
    entries = mr.render_tool_result({"isError": True, "content": [
        {"type": "text", "text": "boom"}]})
    assert entries[0].kind == "notice"
    assert "reported an error" in entries[0].html
    assert entries[1].kind == "text"


def test_empty_content_returns_no_entries():
    assert mr.render_tool_result({"content": []}) == []
    assert mr.render_tool_result({}) == []


def test_content_not_a_list_is_notice():
    entries = mr.render_tool_result({"content": "nope"})
    assert len(entries) == 1 and entries[0].kind == "notice"


def test_non_mapping_result_is_notice():
    entries = mr.render_tool_result(["x"])
    assert entries[0].kind == "notice"


def test_media_limit_applies_through_result():
    entries = mr.render_tool_result(
        {"content": [{"type": "image", "mimeType": "image/png", "data": PNG_1PX}]},
        max_media_bytes=2,
    )
    assert entries[0].kind == "notice"


def test_allowlists_are_exact():
    assert "image/svg+xml" not in mr.IMAGE_MIME_ALLOWLIST
    assert "audio/wav" in mr.AUDIO_MIME_ALLOWLIST


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("APEX2-063-R2 PASS")
    raise SystemExit(code)
