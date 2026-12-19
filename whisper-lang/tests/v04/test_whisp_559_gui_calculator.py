"""WHISP-559 15-line std.ui calculator demo tests."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.vm.full_runtime import run_whisper_program


DEMO = ROOT / "examples" / "gui_calculator.wh"


class _Buttons(HTMLParser):
    def __init__(self):
        super().__init__()
        self.buttons = []
        self._current = None

    def handle_starttag(self, tag, attrs):
        if tag == "button":
            self._current = {key: value for key, value in attrs}

    def handle_data(self, data):
        if self._current is not None:
            self._current["label"] = data

    def handle_endtag(self, tag):
        if tag == "button" and self._current is not None:
            self.buttons.append(self._current)
            self._current = None


def test_demo_renders_std_ui_and_computes_button_sequence():
    source = DEMO.read_text(encoding="utf-8")
    assert len(source.splitlines()) == 15
    _ret, output, _env = run_whisper_program(source, source_path=DEMO, capture_stdout=True)
    assert output[0] == "WHISP_559_GUI_CALCULATOR_PASS"
    document = "\n".join(output[1:])
    assert "<!DOCTYPE html>" in document and "width:380px;height:520px" in document
    assert 'id="display"' in document and "grid-template-columns:repeat(4,1fr)" in document
    assert "readonly" in document and 'onclick="' in document
    node = shutil.which("node")
    if node:
        parser = _Buttons()
        parser.feed(document)
        buttons = {button["label"]: button["onclick"] for button in parser.buttons}
        assert {"C", "0", "7", "+", "=", "."} <= buttons.keys()
        script = (
            "const fs=require('fs'),vm=require('vm'),buttons=JSON.parse(fs.readFileSync(0,'utf8'));"
            "const display={value:''},document={getElementById:()=>display};"
            "for(const key of ['7','+','2','='])vm.runInNewContext(buttons[key],{document});"
            "if(display.value!==9)throw Error('7 + 2 should equal 9, got '+display.value);"
            "vm.runInNewContext(buttons['C'],{document});"
            "if(display.value!=='')throw Error('clear button did not clear display');"
            "process.stdout.write('CALCULATOR_INTERACTION_PASS');"
        )
        run = subprocess.run(
            [node, "-e", script], input=json.dumps(buttons), text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=15,
        )
        assert run.returncode == 0 and run.stdout == "CALCULATOR_INTERACTION_PASS", run.stdout


def main() -> int:
    code = pytest.main(["-q", "-p", "no:cacheprovider", str(Path(__file__))])
    if code == 0:
        print("WHISP_559_GUI_CALCULATOR_TESTS_PASS")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
