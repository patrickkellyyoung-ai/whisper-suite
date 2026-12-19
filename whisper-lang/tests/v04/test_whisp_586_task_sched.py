"""Parse generated definitions and execute their real argv, without scheduling."""
from datetime import datetime, timezone
import os
from pathlib import Path
import shlex
import subprocess
import sys
from xml.etree import ElementTree as ET

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from whisper_lang.tools.task_sched import NS, Task, cron_entry, task_xml, validate_cron, whisper_task


def test_xml_escaping_arguments_and_real_execution():
    task = Task("A & B <daily>", (sys.executable, "-c", "import sys;print(sys.argv[1])", "a b & c"), str(ROOT))
    start = datetime(2026, 12, 13, 9, 30, tzinfo=timezone.utc)
    root = ET.fromstring(task_xml(task, start, daily=True))
    def text(path):
        return root.findtext("/".join(f"{{{NS}}}{part}" for part in path.split("/")))
    assert text("RegistrationInfo/Description") == task.name
    assert text("Triggers/CalendarTrigger/StartBoundary") == start.isoformat()
    assert text("Triggers/CalendarTrigger/ScheduleByDay/DaysInterval") == "1"
    assert text("Actions/Exec/WorkingDirectory") == str(ROOT)
    if os.name == "nt":
        command = subprocess.list2cmdline([text("Actions/Exec/Command")]) + " " + text("Actions/Exec/Arguments")
    else:
        command = list(task.argv)
    run = subprocess.run(command, capture_output=True, text=True, check=True)
    assert run.stdout.strip() == "a b & c"
    once = ET.fromstring(task_xml(task, start))
    assert once.find(f"{{{NS}}}Triggers/{{{NS}}}TimeTrigger") is not None


def test_cron_quotes_and_percent():
    task = Task("safe", ("/usr/bin/python3", "-c", "print('100% & done')"))
    entry = cron_entry(task, "*/15  8-18 * * 1,5")
    schedule, command = entry.rstrip("\n").split(" ", 5)[:5], entry.rstrip("\n").split(" ", 5)[5]
    assert schedule == ["*/15", "8-18", "*", "*", "1,5"]
    assert r"\%" in command
    assert shlex.split(command.replace(r"\%", "%")) == list(task.argv)
    assert "cd -- '/a b' &&" in cron_entry(Task("cwd", ("echo", "ok"), "/a b"), "* * * * *")


@pytest.mark.parametrize("expression", ["* * * *", "60 * * * *", "* 24 * * *", "* * 0 * *",
                                      "* * * 13 *", "* * * * 8", "5-2 * * * *",
                                      "*/0 * * * *", "* * * * MON", "* * * * *\nevil"])
def test_invalid_schedules_are_errors(expression):
    with pytest.raises(ValueError):
        validate_cron(expression)


def test_whisper_app_and_real_module_cli(tmp_path):
    app = tmp_path / "daily report.wh"
    app.write_text('print("report")\n', encoding="utf-8")
    task = whisper_task(app)
    assert task.argv[-1] == str(app.resolve())
    result = subprocess.run([sys.executable, "-m", "whisper_lang.tools.task_sched", str(app),
                             "--cron", "0 9 * * *"], cwd=ROOT, capture_output=True, text=True, check=True)
    assert result.stdout.startswith("0 9 * * * ") and "daily report.wh" in result.stdout
    with pytest.raises(ValueError):
        task_xml(task, datetime(2026, 12, 13))
    with pytest.raises(ValueError):
        Task("bad", ("echo", "x\nanother command"))
    with pytest.raises(FileNotFoundError):
        whisper_task(tmp_path / "missing.wh")


def main():
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("WHISP-586 PASS")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
