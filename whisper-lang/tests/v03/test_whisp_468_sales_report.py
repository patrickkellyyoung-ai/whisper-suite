"""Execute the real Whisper dashboard and verify its data and saved artifacts."""

from __future__ import annotations

import csv
from html.parser import HTMLParser
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
DEMO = ROOT / "examples" / "sales_report.wh"
TOKEN = "WHISP468_SALES_REPORT_OK"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from whisper_lang.vm.full_runtime import WhisperRuntimeError, run_whisper_program


class DashboardParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tables = 0
        self.svg_charts = 0
        self.cells = []
        self.in_cell = False

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.tables += 1
        if tag == "svg":
            self.svg_charts += 1
        if tag == "td":
            self.in_cell = True

    def handle_endtag(self, tag):
        if tag == "td":
            self.in_cell = False

    def handle_data(self, data):
        if self.in_cell:
            self.cells.append(data)


def check_artifacts(directory):
    with (directory / "sales_report.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert rows == [
        {"region": "North", "revenue": "150", "orders": "2"},
        {"region": "West", "revenue": "140", "orders": "2"},
        {"region": "South", "revenue": "80", "orders": "1"},
    ]
    svg = ET.parse(directory / "sales_report.svg").getroot()
    ns = {"svg": "http://www.w3.org/2000/svg"}
    assert svg.tag == "{http://www.w3.org/2000/svg}svg"
    text = {element.text for element in svg.findall(".//svg:text", ns)}
    assert {"North", "West", "South", "150", "140", "80"} <= text
    bars = svg.findall(".//svg:rect", ns)[-3:]
    assert len(bars) == 3
    heights = [float(bar.attrib["height"]) for bar in bars]
    assert heights[0] > heights[1] > heights[2] > 0
    document = (directory / "sales_report.html").read_text(encoding="utf-8")
    parser = DashboardParser()
    parser.feed(document)
    parser.close()
    assert parser.tables == parser.svg_charts == 1
    assert parser.cells == ["North", "150", "2", "West", "140", "2", "South", "80", "1"]
    assert "Active revenue: 370" in document
    assert (directory / "sales_report.svg").read_text(encoding="utf-8") in document


def test_actual_whisper_program(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result, output, _ = run_whisper_program(
        DEMO.read_text(encoding="utf-8"), source_path=DEMO, capture_stdout=True
    )
    assert result == {"rows": 6, "active_rows": 5, "regions": 3, "revenue": 370}
    assert TOKEN in output
    assert "Active revenue: 370" in output
    check_artifacts(tmp_path)


def test_standalone_language_cli(tmp_path):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), env.get("PYTHONPATH")]))
    result = subprocess.run(
        [sys.executable, "-m", "whisper_lang.cli.main", "run", str(DEMO)],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert TOKEN in result.stdout
    assert "Active revenue: 370" in result.stdout
    check_artifacts(tmp_path)


def test_write_failure_never_prints_success(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "sales_report.csv").mkdir()
    with pytest.raises(WhisperRuntimeError, match="unwrap.*Err"):
        run_whisper_program(DEMO.read_text(encoding="utf-8"), source_path=DEMO)
    assert TOKEN not in capsys.readouterr().out
    assert not (tmp_path / "sales_report.html").exists()


def main():
    result = pytest.main([str(Path(__file__).resolve()), "-q"])
    if result == 0:
        print(TOKEN)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
