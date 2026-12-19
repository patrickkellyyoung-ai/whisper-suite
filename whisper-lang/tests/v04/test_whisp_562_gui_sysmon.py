"""WHISP-562 25-line live system monitor GUI tests."""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib import sys_lib as metrics
from whisper_lang.vm.full_runtime import run_whisper_program


DEMO = ROOT / "examples" / "gui_sysmon.wh"


class _Buttons(HTMLParser):
    def __init__(self):
        super().__init__()
        self.buttons = []
        self.current = None

    def handle_starttag(self, tag, attrs):
        if tag == "button":
            self.current = dict(attrs)

    def handle_endtag(self, tag):
        if tag == "button" and self.current is not None:
            self.buttons.append(self.current)
            self.current = None


def test_demo_renders_live_sys_lib_metrics_in_std_ui_window():
    source = DEMO.read_text(encoding="utf-8")
    assert len(source.splitlines()) == 25
    _ret, output, _env = run_whisper_program(source, source_path=DEMO, capture_stdout=True)
    assert output[0] == "WHISP_562_GUI_SYSMON_PASS"
    page = "\n".join(output[1:])
    actual = metrics.snapshot()
    assert "Whisper System Monitor" in page
    assert actual["os"]["node"] in page
    assert actual["cpu"]["model"] in page
    memory = re.search(r"Memory</h2><p[^>]*>[^()]+\(([\d.]+)%\)", page)
    disk = re.search(r"Disk</h2><p[^>]*>[^()]+\(([\d.]+)%\)", page)
    assert memory and abs(float(memory.group(1)) - actual["memory"]["percent"]) < 1.0
    assert disk and abs(float(disk.group(1)) - actual["disk"]["percent"]) < 1.0
    assert re.search(r"\d+(?:\.\d+)?% busy on one core", page)
    assert "Refresh live metrics" in page and "location.reload()" in page
    assert page.count("<article ") == 6
    node = shutil.which("node")
    if node:
        parser = _Buttons()
        parser.feed(page)
        assert len(parser.buttons) == 1
        handler = parser.buttons[0]["onclick"]
        code = (
            "const vm=require('vm');let reloaded=false;"
            "vm.runInNewContext(process.argv[1],{location:{reload(){reloaded=true}}});"
            "if(!reloaded)throw Error('refresh button must reload for fresh metrics');"
        )
        run = subprocess.run([node, "-e", code, handler], text=True,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=15)
        assert run.returncode == 0, run.stdout


def main() -> int:
    code = pytest.main(["-q", "-p", "no:cacheprovider", str(Path(__file__))])
    if code == 0:
        print("WHISP_562_GUI_SYSMON_TESTS_PASS")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
