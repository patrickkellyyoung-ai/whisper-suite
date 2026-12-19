"""Generate Task Scheduler XML or numeric cron entries; never register tasks."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import re
import shlex
import subprocess
import sys
from xml.etree import ElementTree as ET

NS = "http://schemas.microsoft.com/windows/2004/02/mit/task"


def _text(value: str):
    if not isinstance(value, str) or not value or any(ord(c) < 32 for c in value):
        raise ValueError("task values must be nonempty strings without control characters")


@dataclass(frozen=True)
class Task:
    name: str
    argv: tuple[str, ...]
    cwd: str | None = None

    def __post_init__(self):
        _text(self.name)
        if not isinstance(self.argv, tuple) or not self.argv:
            raise ValueError("argv must be a nonempty tuple")
        for argument in self.argv:
            _text(argument)
        if self.cwd is not None:
            _text(self.cwd)


def task_xml(task: Task, start: datetime, *, daily: bool = False) -> str:
    if not isinstance(start, datetime) or start.utcoffset() is None:
        raise ValueError("start must be a timezone-aware datetime")
    if type(daily) is not bool:
        raise ValueError("daily must be boolean")
    def node(parent, name, value=None):
        element = ET.SubElement(parent, f"{{{NS}}}{name}")
        if value is not None:
            element.text = value
        return element
    root = ET.Element(f"{{{NS}}}Task", version="1.2")
    node(node(root, "RegistrationInfo"), "Description", task.name)
    trigger = node(node(root, "Triggers"), "CalendarTrigger" if daily else "TimeTrigger")
    node(trigger, "StartBoundary", start.isoformat(timespec="seconds"))
    node(trigger, "Enabled", "true")
    if daily:
        node(node(trigger, "ScheduleByDay"), "DaysInterval", "1")
    settings = node(root, "Settings")
    node(settings, "MultipleInstancesPolicy", "IgnoreNew")
    node(settings, "StartWhenAvailable", "true")
    node(settings, "Enabled", "true")
    action = node(node(root, "Actions"), "Exec")
    node(action, "Command", task.argv[0])
    node(action, "Arguments", subprocess.list2cmdline(task.argv[1:]))
    if task.cwd is not None:
        node(action, "WorkingDirectory", task.cwd)
    return ET.tostring(root, encoding="unicode", xml_declaration=True)


def validate_cron(expression: str) -> str:
    if not isinstance(expression, str) or any(c in expression for c in "\r\n\0"):
        raise ValueError("cron requires a single-line five-field expression")
    fields = expression.split()
    if len(fields) != 5:
        raise ValueError("cron requires five numeric fields")
    for field, (low, high) in zip(fields, ((0, 59), (0, 23), (1, 31), (1, 12), (0, 7))):
        for part in field.split(","):
            match = re.fullmatch(r"(\*|\d+(?:-\d+)?)(?:/(\d+))?", part)
            if match is None:
                raise ValueError(f"unsupported cron field {field!r}")
            base, step = match.groups()
            if step is not None and (int(step) < 1 or (base != "*" and "-" not in base)):
                raise ValueError("cron steps require a wildcard or range and must be positive")
            if base != "*":
                values = [int(value) for value in base.split("-")]
                if any(not low <= value <= high for value in values) or values != sorted(values):
                    raise ValueError(f"cron field {field!r} is out of range")
    return " ".join(fields)


def cron_entry(task: Task, expression: str) -> str:
    """POSIX cron shell quoting; percent escaping is required even inside quotes."""
    schedule = validate_cron(expression)
    command = shlex.join(task.argv)
    if task.cwd is not None:
        command = f"cd -- {shlex.quote(task.cwd)} && {command}"
    return schedule + " " + command.replace("%", r"\%") + "\n"


def whisper_task(path: str | Path, *, python: str = sys.executable) -> Task:
    app = Path(path).resolve()
    if app.suffix.lower() != ".wh":
        raise ValueError("Whisper task requires a .wh application")
    if not app.is_file():
        raise FileNotFoundError(app)
    return Task(app.stem, (python, "-m", "whisper_lang.cli.main", "run", str(app)),
                str(Path(__file__).resolve().parents[2]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--cron")
    group.add_argument("--start", type=datetime.fromisoformat)
    parser.add_argument("--daily", action="store_true")
    args = parser.parse_args(argv)
    task = whisper_task(args.app)
    if args.cron is not None:
        if args.daily:
            parser.error("--daily requires --start")
        print(cron_entry(task, args.cron), end="")
    else:
        print(task_xml(task, args.start, daily=args.daily))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
