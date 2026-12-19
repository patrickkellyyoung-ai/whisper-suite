# Everyday Automation Cookbook

These recipes exercise the standalone Python APIs shipped with Whisper. They
are not new `.wh` syntax: use the existing `pyimport` bridge when integrating
them into a Whisper program. Run Python from the `whisper_lang` project root.
No IDE, remote service, package installation, or administrator access is needed.

Set `WHISPER_WORKDIR` to a directory you own before running the recipes. In
PowerShell: `$env:WHISPER_WORKDIR = 'C:\my-owned-workspace'`. The recipes create
only named files in this directory. Do not point it at another user's workspace.

## Preview before writing

`SafetyGuard` defaults to dry-run, returning a distinct `DryRun`, not a successful
action value. Actual destructive actions require an explicit boolean approval.
For interactive use, pass `approve=terminal_approval`; it refuses non-terminal
input. A callback is not a sandbox: it can perform arbitrary work once admitted.

```python
import os
from pathlib import Path
from whisper_lang.stdlib.auto_safety import DryRun, SafetyGuard

work = Path(os.environ["WHISPER_WORKDIR"])
work.mkdir(parents=True, exist_ok=True)
report = work / "preview-report.txt"
preview = SafetyGuard()
result = preview.execute("write preview report", lambda: report.write_text("ready"))
assert isinstance(result, DryRun) and not result.executed
assert preview.events[-1].outcome == "dry-run"
print("preview: action not executed")
```

For unattended automation, do not replace approval with an always-true function
for arbitrary input. Validate the exact planned operations first and authorize
only that bounded plan. Passing `destructive=False` is a caller assertion about
the operation, not an automatic risk analysis.

## Stop before the next action

A persistent kill marker allows another script to request a stop. An in-memory
switch works between callbacks in the current process. Checks occur before each
action and again after approval; they cannot interrupt a callback already running.
Permission and I/O failures are errors, not interpreted as a missing stop marker.

```python
from whisper_lang.stdlib.auto_safety import KillSwitch, SafetyGuard, Stopped

switch = KillSwitch()
guard = SafetyGuard(dry_run=False, kill_switch=switch)
switch.stop()
try:
    guard.execute("stopped operation", lambda: print("must not run"), destructive=False)
except Stopped:
    assert guard.events[-1].outcome == "stopped"
    print("kill switch: action blocked")
else:
    raise AssertionError("kill switch failed")
```

For cross-script stops use `KillSwitch(work / "STOP")` and create that marker from
the controlling process. Removing a marker does not reset an in-memory `stop()`.

## Prevent duplicate instances

The persistent sidecar identifies a kernel-backed advisory lock. It is not a PID
file and must not be deleted to "clear" a held lock: doing so can split ownership.
The OS releases locks when a process exits. All cooperating scripts must use the
same path on a local filesystem. This is not a distributed locking protocol.

```python
import os
from pathlib import Path
from whisper_lang.stdlib.lockfile_lib import FileLock, LockUnavailable

path = Path(os.environ["WHISPER_WORKDIR"]) / "cookbook.instance.lock"
with FileLock(path, timeout=1):
    try:
        with FileLock(path):
            raise AssertionError("two owners acquired one lock")
    except LockUnavailable:
        print("single instance: contender blocked")
with FileLock(path):
    print("single instance: released and reacquired")
```

## Publish events across scripts

Each logical subscriber has its own durable name and topic cursor. `poll()` does
not acknowledge delivery; `ack(id)` acknowledges that event and all earlier events
on its topic. Process work before ACK and make handlers idempotent: delivery is
at least once until acknowledged. Sharing one subscriber name is not a leased
competing-worker queue. Events are retained in SQLite; plan storage accordingly.

```python
import os
from pathlib import Path
from whisper_lang.stdlib.event_bus import EventBus

database = Path(os.environ["WHISPER_WORKDIR"]) / "cookbook.events.sqlite"
with EventBus(database) as publisher, EventBus(database) as consumer:
    subscription = consumer.subscribe("cookbook-reader", "reports")
    event_id = publisher.publish("reports", {"status": "ready", "rows": 42})
    events = subscription.poll()
    event = next(event for event in events if event.id == event_id)
    assert event.payload == {"status": "ready", "rows": 42}
    subscription.ack(event.id)
    assert subscription.poll() == ()
print("event bus: published, consumed, acknowledged")
```

Use a separate database or subscriber name for unrelated applications. Retry and
queue handlers must not acknowledge a failed operation as completed.

## Fetch feeds and test transient HTTP failures offline

The fixture binds only to `127.0.0.1`, records requests, and closes its sockets on
context exit. RSS accepts bounded UTF-8 RSS 2.0 and Atom with explicit XML/item
errors; dates are source text. It rejects DTD/entity declarations. HTTP failures
propagate rather than returning an empty success-shaped feed.

```python
from urllib.error import HTTPError
from whisper_lang.stdlib.mock_http import MockHTTP, Response
from whisper_lang.stdlib.retry_lib import retry
from whisper_lang.stdlib.rss_lib import fetch_feed

feed = b'<rss version="2.0"><channel><title>Local</title><item><title>Ready</title></item></channel></rss>'
attempts = []
def respond(request):
    attempts.append(request.target)
    return Response(b"temporarily unavailable", 503) if len(attempts) == 1 else Response(feed)

with MockHTTP().route("GET", "/feed", respond) as server:
    @retry(attempts=2, delay=0.001, exceptions=(HTTPError,))
    def read():
        try:
            return fetch_feed(server.url + "/feed")
        except HTTPError as error:
            error.close()
            raise
    actual = read()
    assert actual.entries[0].title == "Ready"
    assert len(server.requests) == 2
print("feed: recovered after one real HTTP 503")
```

Retry is synchronous and re-raises the original final error. Choose transient
exception classes explicitly; do not retry programming errors by default.
`CircuitBreaker` can reject calls while cooling down and admits one recovery
probe; callbacks must still implement their own network timeouts.

## Generate schedules without registering them

Task Scheduler XML supports timezone-explicit once/daily starts. Cron supports
numeric five-field expressions, with POSIX shell quoting and percent escaping.
Cron output is for a POSIX cron implementation, not Windows Task Scheduler.
Generation never installs a service, modifies crontab, or registers a Windows task.
Inspect the output and register it separately under your own user permissions.

```python
from datetime import datetime, timezone
import sys
from xml.etree import ElementTree as ET
from whisper_lang.tools.task_sched import Task, cron_entry, task_xml

task = Task("Inspect report", (sys.executable, "-c", "print('report ready')"))
xml = task_xml(task, datetime(2026, 12, 14, 9, tzinfo=timezone.utc), daily=True)
assert ET.fromstring(xml).tag.endswith("Task")
cron = cron_entry(task, "0 9 * * 1-5")
assert cron.startswith("0 9 * * 1-5 ")
print("schedule: XML and cron generated, not registered")
```

For an actual `.wh` application, use `whisper_task(path)` or
`python -m whisper_lang.tools.task_sched app.wh --cron "0 9 * * *"`.
For Windows XML use `--start "2026-12-14T09:00:00-06:00" --daily`.
Generation validates that the `.wh` file exists; execution still requires the
standalone CLI's supported language subset and Python environment.

## Verification

`python -m pytest tests\v04\test_whisp_599_automation.py -q` executes every Python
recipe above in an owned test directory. The module-specific tests cover real
cross-process locks/publication, HTTP payloads, approvals and failure paths.
These examples do not claim to test desktop notifications, SMTP delivery,
external websites, task registration, or syntax not implemented by the parser.
