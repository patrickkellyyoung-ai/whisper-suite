# Whisper APEX — User Guide

Whisper APEX is a local-first autonomous coding agent. It runs in your terminal,
talks to a model provider you choose (Ollama, llama.cpp, an OpenAI-compatible
endpoint, or Whisper ATLAS), and edits real projects through guarded tools.
Everything it can do is visible here: the commands, the configuration, the
safety gates, and where each piece lives.

This guide describes the code in this repository. If a command or file is named
below, it exists in the tree.

---

## 1. What APEX is

APEX is a Python package (`apex/`) plus a static browser UI (`ui/`). It has no
server requirement and no build step: the package is imported from the repo
root, and the UI is plain HTML/ES modules opened in a browser.

The working loop is:

1. **Observe** — scan the repository, index symbols, read files.
2. **Plan** — build a task DAG, scope context, gate risky plans.
3. **Validate** — judge each proposed action against policy and user constraints
   *before* it runs.
4. **Execute** — call tools with path and command guards.
5. **Verify** — run builds and tests, capture real output.
6. **Record** — journal the step so a crash can be resumed.

Each stage has its own module; none of them require a network connection except
the model provider itself.

---

## 2. Requirements and installation

- **Python 3.12 or newer.** The package uses modern syntax (`X | None`,
  dataclasses, `match`-free but PEP 604 types).
- **Node.js** is optional. It is only needed for the UI modules and for
  JavaScript-related project builds.
- **No core third-party dependencies.** The agent, tools, planner and runtime
  use the standard library.
- **`cryptography` is optional**, and only needed if you use the encrypted
  secret store (`apex/providers/secrets.py`, which uses Fernet).

There is nothing to `pip install` to run APEX from this checkout. Work from the
repository root so `python -m apex...` resolves the package:

```bash
cd whisper_apex
python --version          # 3.12+
python -m pytest tests/ -q
```

That test command is the full suite: one file per capability under `tests/`.
Run a single suite while working:

```bash
python -m pytest tests/test_apex_118_decision_validator.py -q
```

To use the encrypted secret store, install its one dependency:

```bash
python -m pip install cryptography
```

---

## 3. Choosing a model provider

Provider adapters live in `apex/providers/`. Each speaks the shared
`ModelProvider` contract from `apex/contracts.py` (`list_models`, `capabilities`,
`generate`, `stream`), so the rest of APEX does not care which one you use.

| Provider | Adapter | Default endpoint | Notes |
| --- | --- | --- | --- |
| Ollama | `apex/providers/ollama_adapter.py` | `http://127.0.0.1:11434` | Local models via `/api/tags`, `/api/chat`, `/api/generate`. |
| llama.cpp | `apex/providers/llamacpp_adapter.py` | `http://127.0.0.1:8080` | Talks to `llama-server` (`/health`, `/v1/models`, `/v1/chat/completions`). |
| OpenAI-compatible | `apex/providers/openai_adapter.py` | your `base_url` | OpenAI, OpenRouter, vLLM, LM Studio, and other Chat Completions servers. |
| Whisper ATLAS | `apex/providers/atlas_adapter.py` | discovery-driven | Uses `apex/providers/atlas_discovery.py` and `atlas_profiles.py`. |

Give a cloud adapter its key through the secret store rather than a literal:

```python
from apex.providers.secrets import SecretStore

store = SecretStore("secrets.json")      # creates secrets.json.key on first use
store.set("openai", "sk-...")            # encrypted at rest
```

Then reference it as `api_key="secret://openai"`. The key file is written with
`0600` permissions where the platform supports it. Never commit a secret store
or its `.key` file.

`apex/providers/router.py`, `fallback.py` and `cost_router.py` choose between
providers and handle retries; `apex/providers/classifier.py` labels task type so
the router can pick a suitable model.

---

## 4. Everyday workflow

### 4.1 Inspect a repository before changing it

```bash
python -m apex.coding.repo_summary .
python -m apex.coding.dep_graph .
python -m apex.coding.build_detect .
```

- `apex/coding/repo_summary.py` produces a grounded architecture summary in
  which every citation is a real file/line.
- `apex/coding/dep_graph.py` maps imports between modules.
- `apex/coding/build_detect.py` finds the project's real build command instead
  of guessing one.

### 4.2 Plan

`apex/planning/dag.py` models task dependencies; `approval_gate.py` decides
which planned steps need a human. Plan artifacts are handled by
`apex/planning/artifacts.py`, and `conflict_detect.py` flags plans that touch
the same files twice.

### 4.3 Validate every action before it runs

Two independent gates protect the workspace.

**User constraints** — `apex/reasoning/constraints.py` turns firm instructions
("never edit `tests/`", "only change files under `src/`", "no network", "at most
3 files") into durable rules. Soft wording such as "prefer" or "if possible" is
deliberately ignored so a preference never becomes a hard block. Constraints can
be revoked or superseded, and their history is append-only.

**Decision validation** — `apex/reasoning/validator.py` judges a proposed
`Action` against a `Policy` and returns `APPROVE`, `REQUIRE_APPROVAL` or
`REJECT` with per-finding severity. It blocks workspace escapes, unknown tools,
forbidden deletions, write caps, catastrophic shell commands and offline network
access; it asks a human before deletions, protected-path writes, elevated-risk
steps, and irreversible actions without a dry run. If a `ConstraintTracker` is
attached, its violations are folded in.

```python
from apex.reasoning.validator import Action, DecisionValidator, Policy

gate = DecisionValidator(Policy(workspace_root=".", allow_network=False))
decision = gate.validate(Action(tool="fs_write", paths_write=("apex/new.py",),
                                description="adds a module"))
print(decision.verdict.value)          # APPROVE / REQUIRE_APPROVAL / REJECT
```

### 4.4 Execute with guarded tools

Tools are in `apex/tools/`: `fs_read.py`, `fs_write.py`, `fs_edit.py`,
`fs_rollback.py`, `exec_limits.py`, and the MCP bridge (`mcp_client.py`,
`mcp_broker.py`, `mcp_grants.py`, `mcp_audit.py`). Browser and desktop control
live beside them (`browser_*.py`, `desktop_*.py`).

Every command passes `apex/tools/cmd_policy.py` first. Shell commands are
labelled LOW, MEDIUM, HIGH or CRITICAL; root wipes, disk formats and network
exfiltration are refused even when a caller asks for a destructive override.

### 4.5 Verify with real output

`apex/coding/build_runner.py` runs the detected build and turns compiler output
into structured diagnostics. `apex/coding/test_runner.py` runs the test command
and reports exit status. `apex/coding/regression_check.py` and `repro_runner.py`
re-run what failed. Never report success without an exit status of zero.

### 4.6 Use the UI panels

Open `ui/index.html` in a browser. The shell loads its behaviour from
`ui/js/`:

| Module | Panel |
| --- | --- |
| `ui/js/tasks.js` | task queue and progress |
| `ui/js/workspace.js` | files, changes and artifacts |
| `ui/js/recovery.js` | session save/restore, staleness and rollback |
| `ui/js/explorer.js` | authorized project file explorer |
| `ui/js/editor.js` | syntax-highlighted editor |
| `ui/js/diff_viewer.js` | unified diff viewer |
| `ui/js/terminal.js` | controlled terminal output |
| `ui/js/build_panel.js` | build and test results |
| `ui/js/roster.js` | active agent roster |
| `ui/js/dag_graph.js` | task dependency graph |
| `ui/js/timeline.js` | activity and tool-call timeline |
| `ui/js/resources.js` | token, latency and budget dashboard |
| `ui/js/failures.js` | blocked tasks and failure evidence |
| `ui/js/approvals.js` | privileged action approval queue |
| `ui/js/permissions.js` | per-agent permission editor |
| `ui/js/replay.js` | recorded execution replay |
| `ui/js/wizard.js` | provider setup wizard |
| `ui/js/mcp_setup.js` | MCP server configuration |

Panels are data models; the shell renders them. For example, the build panel
refuses to call a run passed when no exit status was captured, and the failures
panel keeps a per-severity SLA so stale blocks surface.

### 4.7 Resume after a crash

`apex/runtime/journal.py` records each step durably. `apex/runtime/resume.py`
replays a journal against a fresh process, and `apex/runtime/recovery.py` plus
`recovery_api.py` expose recovery to the server. `apex/runtime/stall_detect.py`
flags loops that stop making progress. In the browser,
`ui/js/recovery.js` restores the last validated UI session, rejects a
checksum-mismatched payload instead of trusting it, and flags expired or
foreign-workspace sessions rather than silently discarding work.

---

## 5. Security model

APEX assumes the model can be wrong, so safety does not depend on it.

- **Command classification.** `apex/tools/cmd_policy.py` labels risk and refuses
  catastrophic commands. There is no "force" flag that unlocks a root wipe.
- **Workspace boundary.** `apex/server/workspaces.py` registers canonical roots
  and resolves every path with symlink resolution, so `..` and symlinks that
  point outside are rejected. Unregistering a workspace never deletes files.
- **Pre-action validation.** `apex/reasoning/validator.py` is the gate described
  in section 4.3; `enforce()` raises instead of running a rejected action.
- **Emergency stop.** `apex/server/estop.py` implements a one-way, fail-closed
  latch: `trip()` stops everything, it survives restarts, corrupt state counts
  as tripped, and only an explicit `reset()` with the operator key clears it.
- **Human takeover.** `apex/server/takeover.py` pauses the agent and hands
  control to a person without losing the run.
- **Approvals and permissions.** `ui/js/approvals.js` and
  `ui/js/permissions.js` front the approval queue and per-agent permissions.
- **Secrets.** `apex/providers/secrets.py` encrypts keys at rest and redacts
  secret-bearing values in exports; `apex/providers/audit_trail.py` records who
  used which provider and model.
- **Local by default.** Ollama and llama.cpp point at loopback addresses. Cloud
  endpoints are opt-in and require an explicit `base_url` and key.

If any of these gates refuses an action, the correct response is to read the
finding, not to bypass the gate.

---

## 6. Troubleshooting

| Symptom | Likely cause | What to do |
| --- | --- | --- |
| `PROVIDER_UNAVAILABLE` | provider not running | start Ollama or `llama-server`, or check `base_url` |
| `MODEL_NOT_FOUND` | model not pulled/served | `ollama pull <model>` or pick a model from `list_models()` |
| `AUTH_ERROR` | bad or missing key | store the key with `SecretStore` and use `secret://<name>` |
| `toolchain not installed` | build tool missing | install the compiler the project needs; `build_detect` reports what it found |
| `path escapes workspace` | action targeted outside the root | register the correct workspace in `apex/server/workspaces.py` |
| `emergency stop is latched` | `trip()` was called | operator runs `reset()` with the reset key |
| Session restored as stale | older than the TTL or another workspace | confirm before continuing; `ui/js/recovery.js` reports the reason |
| Tests pass locally but not in the loop | build used a stale command | re-run `python -m apex.coding.build_detect .` |

---

## 7. Where things live

```
apex/
  contracts.py        shared dataclasses, risk levels, ApexError
  coding/             repo scan, symbols, deps, builds, tests, git, patches
  planning/           DAG, approval gate, artifacts, parallel execution
  reasoning/          user constraints, pre-action decision validator
  memory/             ingestion, chunking, retrieval, citations, deletion
  eval/               outcomes, experiments, failure patterns, recommendations
  providers/          Ollama, llama.cpp, OpenAI-compatible, ATLAS adapters
  runtime/            loop, lifecycle, journal, resume, recovery, stall detection
  server/             emergency stop, human takeover, workspace boundary
  tools/              filesystem, shell policy, MCP bridge, browser, desktop
ui/
  index.html          application shell
  js/                 one ES module per panel
tests/                one suite per capability, run with pytest
docs/                 this guide
```

---

## 8. Contributing rules

1. **Real code only.** No stubs, no fake tool output, no placeholder assertions.
2. **Tests must execute the real thing.** A test that mocks the module under
   test does not prove the module works.
3. **Report what you ran.** Paste the command and its real output; say plainly
   when a check could not run.
4. **Keep gates intact.** Do not weaken a validation rule, assertion or error
   path to make a check pass; fix the cause.
5. **One change at a time.** Small, reviewable steps are easier to verify and to
   roll back.
