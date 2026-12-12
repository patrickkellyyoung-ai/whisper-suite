"""APEX-134 acceptance tests: controlled terminal output panel (ui/js/terminal.js).

The module is ES JavaScript, so every test executes the real file under Node
and asserts on the buffer/render results it produces. Nothing is stubbed.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "ui" / "js" / "terminal.js"


def run_node(script: str, timeout: float = 60.0) -> str:
    """Run an ESM script that imports the real terminal.js and prints JSON."""
    source = (
        f'import * as T from {json.dumps(MODULE.as_uri())};\n'
        + script
    )
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", source],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"node exited {proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return proc.stdout.strip()


def test_module_file_exists_and_is_an_es_module():
    assert MODULE.is_file()
    text = MODULE.read_text(encoding="utf-8")
    assert "export class TerminalBuffer" in text
    assert "export function renderTerminalHTML" in text


def test_strip_ansi_removes_colour_cursor_and_title_sequences():
    out = run_node(
        """
const raw = "\\u001b[31mred\\u001b[0m normal \\u001b[2K\\u001b[1Gmoved";
const title = "\\u001b]0;window title\\u0007body";
console.log(JSON.stringify([T.stripAnsi(raw), T.stripAnsi(title)]));
"""
    )
    stripped, cleared = json.loads(out)
    assert stripped == "red normal moved"
    assert cleared == "body"


def test_partial_lines_are_reassembled_across_writes():
    out = run_node(
        """
const buf = new T.TerminalBuffer();
buf.write("build");
buf.write("ing ");
buf.write("now\\n");
buf.write("second line");
console.log(JSON.stringify({ lines: buf.lines.map(l => l.text), text: buf.toText(),
                             count: buf.lineCount }));
"""
    )
    data = json.loads(out)
    assert data["lines"] == ["building now"]
    assert data["count"] == 2, "the unterminated line still counts as a visible line"
    assert data["text"] == "building now\nsecond line"


def test_carriage_return_overwrites_the_current_line():
    out = run_node(
        """
const buf = new T.TerminalBuffer();
buf.write("progress   0%\\rprogress  50%\\rprogress 100%\\ndone\\n");
console.log(JSON.stringify(buf.lines.map(l => l.text)));
"""
    )
    lines = json.loads(out)
    assert lines == ["progress 100%", "done"], "a progress bar must not leave a trail"


def test_backspace_edits_the_pending_line():
    out = run_node(
        """
const buf = new T.TerminalBuffer();
buf.write("abc\\b\\bXY\\n");
console.log(JSON.stringify(buf.lines.map(l => l.text)));
"""
    )
    assert json.loads(out) == ["aXY"]


def test_control_characters_and_tabs_are_normalised():
    out = run_node(
        """
const buf = new T.TerminalBuffer({ tabWidth: 2 });
buf.write("a\\u0007b\\tcore\\u0000d\\n");
console.log(JSON.stringify(buf.lines.map(l => l.text)));
"""
    )
    assert json.loads(out) == ["ab  cored"], "bell/NUL are dropped and tabs expand"


def test_scrollback_is_bounded_and_counts_dropped_lines():
    out = run_node(
        """
const buf = new T.TerminalBuffer({ maxLines: 3 });
for (let i = 1; i <= 10; i += 1) buf.write(`line ${i}\\n`);
console.log(JSON.stringify({ lines: buf.lines.map(l => l.text), dropped: buf.dropped }));
"""
    )
    data = json.loads(out)
    assert data["lines"] == ["line 8", "line 9", "line 10"]
    assert data["dropped"] == 7, "evicted output must be counted, not silently lost"


def test_a_single_huge_chunk_is_truncated_at_the_cap():
    out = run_node(
        """
const buf = new T.TerminalBuffer({ maxChunkBytes: 100 });
buf.write("x".repeat(5000) + "\\n");
buf.flush();
console.log(JSON.stringify({ kept: buf.toText().length, truncated: buf.truncatedBytes > 0 }));
"""
    )
    data = json.loads(out)
    assert 0 < data["kept"] <= 100
    assert data["truncated"] is True


def test_rendered_html_escapes_untrusted_output():
    out = run_node(
        """
const buf = new T.TerminalBuffer();
buf.write('<img src=x onerror="alert(1)"> & <b>bold</b>\\n');
const html = T.renderTerminalHTML(buf);
console.log(JSON.stringify(html));
"""
    )
    html = json.loads(out)
    assert "<img" not in html and "<b>" not in html
    assert "&lt;img src=x onerror=&quot;alert(1)&quot;&gt;" in html
    assert "&amp;" in html


def test_rendered_html_surfaces_dropped_and_truncated_notices():
    out = run_node(
        """
const buf = new T.TerminalBuffer({ maxLines: 2, maxChunkBytes: 40 });
buf.write("y".repeat(200) + "\\n");
for (let i = 0; i < 5; i += 1) buf.write(`l${i}\\n`);
const html = T.renderTerminalHTML(buf);
console.log(JSON.stringify({ html, dropped: buf.dropped,
                             notice: html.includes("terminal-notice") }));
"""
    )
    data = json.loads(out)
    assert data["dropped"] == 3
    assert data["notice"] is True
    assert "dropped from scrollback" in data["html"]
    assert "truncated by the output cap" in data["html"]


def test_streams_are_tagged_and_follow_is_reflected_in_the_markup():
    out = run_node(
        """
const panel = T.createTerminal();
panel.write("ok\\n");
panel.write("warning\\n", "stderr");
const following = panel.html;
panel.setFollow(false);
const paused = panel.html;
console.log(JSON.stringify({ following, paused, lines: panel.buffer.lines }));
"""
    )
    data = json.loads(out)
    assert data["lines"][1]["stream"] == "stderr"
    assert 'stream-stderr">warning' in data["following"]
    assert 'data-follow="true"' in data["following"]
    assert 'data-follow="false"' in data["paused"]


def test_clear_resets_buffer_and_counters():
    out = run_node(
        """
const panel = T.createTerminal({ maxLines: 2 });
for (let i = 0; i < 6; i += 1) panel.write(`l${i}\\n`);
const before = { dropped: panel.buffer.dropped, lines: panel.buffer.lineCount };
panel.clear();
console.log(JSON.stringify({ before, after: { dropped: panel.buffer.dropped,
                                              lines: panel.buffer.lineCount,
                                              html: panel.html } }));
"""
    )
    data = json.loads(out)
    assert data["before"] == {"dropped": 4, "lines": 2}
    assert data["after"]["dropped"] == 0
    assert data["after"]["lines"] == 0


def test_attach_terminal_renders_into_a_container_element():
    out = run_node(
        """
const fake = { innerHTML: "", scrollTop: 0, scrollHeight: 42 };
const panel = T.attachTerminal(fake, { maxLines: 50 });
panel.write("hello\\n");
console.log(JSON.stringify({ html: fake.innerHTML, scrolled: fake.scrollTop,
                             hasOutput: fake.innerHTML.includes("terminal-output") }));
"""
    )
    data = json.loads(out)
    assert data["hasOutput"] is True
    assert "hello" in data["html"], "attach must render through the live container"


def test_long_process_stream_stays_bounded():
    """20k writes of a growing process must not grow memory linearly."""
    out = run_node(
        """
const panel = T.createTerminal({ maxLines: 100 });
for (let i = 0; i < 20000; i += 1) panel.write(`row ${i} ${".".repeat(40)}\\n`);
console.log(JSON.stringify({ lines: panel.buffer.lineCount, dropped: panel.buffer.dropped,
                             bytes: panel.buffer.bytesIn }));
"""
    )
    data = json.loads(out)
    assert data["lines"] == 100
    assert data["dropped"] == 19900
    assert data["bytes"] > 0


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v", "-s"])
    if rc == 0:
        print("APEX_134 PASS: terminal output is ANSI-stripped, reassembled, "
              "scrollback- and chunk-bounded, HTML-escaped, stream-tagged and "
              "autoscroll-aware")
        print("APEX_134_OK")
    raise SystemExit(rc)
