"""Generate Whisper APEX Wave 1 (95 tickets, APEX-001..095) and Wave 2 (80 tickets, APEX-096..175)
plans, and stage Wave 1 into Agora while keeping Agora LOCKED."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects")
from swarm_agora import agora_ledger as L

REPO_ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_apex")
PLAN_F1 = REPO_ROOT / "plans" / "apex_frenzy1_tickets.json"
PLAN_F2 = REPO_ROOT / "plans" / "apex_frenzy2_tickets.json"

# (id_num, group, tier, points, title, file, deliverable, acceptance)
WAVE1_SPECS: list[tuple[int, str, str, int, str, str, str, str]] = [
    # GROUP 1: CORE ARCHITECTURE (APEX-001..025)
    (1, "Group 1 — Core Architecture", "M", 330, "Core agent lifecycle", "apex/runtime/lifecycle.py",
     "Implement agent state machine supporting CREATED, READY, PLANNING, EXECUTING, WAITING, PAUSED, FAILED, COMPLETED, CANCELLED with SQLite persistence.",
     "pytest tests/test_apex_001_lifecycle.py validates every legal/illegal state transition and persistence."),
    (2, "Group 1 — Core Architecture", "M", 330, "Agent execution loop", "apex/runtime/loop.py",
     "Implement reasoning, tool-selection, execution, observation, and continuation cycle.",
     "pytest tests/test_apex_002_loop.py completes a real multistep task invoking at least three different tools."),
    (3, "Group 1 — Core Architecture", "M", 330, "Agent cancellation", "apex/runtime/cancellation.py",
     "Support cancellation tokens for active tasks, tool calls, and queued operations.",
     "pytest tests/test_apex_003_cancel.py stops further execution and releases resources without corrupting state."),
    (4, "Group 1 — Core Architecture", "M", 330, "Agent checkpointing", "apex/runtime/checkpoint.py",
     "Persist task state, pending actions, completed steps, and execution metadata in WAL SQLite.",
     "pytest tests/test_apex_004_checkpoint.py simulates restart and resumes an interrupted task cleanly."),
    (5, "Group 1 — Core Architecture", "M", 330, "Agent error recovery", "apex/runtime/recovery.py",
     "Classify recoverable vs terminal failures with bounded retries, backoff, and escalation.",
     "pytest tests/test_apex_005_recovery.py triggers recovery on temporary tool failure without infinite loops."),
    (6, "Group 1 — Core Architecture", "M", 330, "Universal model-provider interface", "apex/providers/base.py",
     "Implement provider registry and base adapter for chat, streaming, structured outputs, tool calls, cancellation, and metadata.",
     "pytest tests/test_apex_006_provider_base.py runs the same runtime against two independent providers."),
    (7, "Group 1 — Core Architecture", "M", 330, "Provider capability registry", "apex/providers/capabilities.py",
     "Track context length, tool support, structured-output support, streaming, and input modalities.",
     "pytest tests/test_apex_007_capabilities.py rejects unsupported capability requests before dispatch."),
    (8, "Group 1 — Core Architecture", "M", 330, "Provider configuration", "apex/providers/config.py",
     "Load endpoint URLs, auth references, timeouts, and rate/request limits from TOML/JSON + env overrides.",
     "pytest tests/test_apex_008_config.py configures multiple providers without code changes."),
    (9, "Group 1 — Core Architecture", "M", 330, "Provider health monitoring", "apex/providers/health.py",
     "Track provider availability, latency percentiles, failures, and active request counts.",
     "pytest tests/test_apex_009_health.py accurately flags offline/slow providers."),
    (10, "Group 1 — Core Architecture", "M", 330, "Provider fallback policy", "apex/providers/fallback.py",
     "Policy-controlled fallback preserving context and blocking silent leakage of private data to external cloud APIs.",
     "pytest tests/test_apex_010_fallback.py verifies local->local fallback and blocks unapproved cloud escalation."),
    (11, "Group 1 — Core Architecture", "M", 330, "ATLAS connection adapter", "apex/providers/atlas_adapter.py",
     "Connect APEX to Whisper ATLAS (127.0.0.1:11435) /v1/models, /v1/chat/completions, and /v1/atlas/* endpoints.",
     "pytest tests/test_apex_011_atlas_adapter.py completes real/mocked HTTP conversation via ATLAS contract."),
    (12, "Group 1 — Core Architecture", "M", 330, "ATLAS model discovery", "apex/providers/atlas_discovery.py",
     "Sync registered ATLAS models, formats, load status, and compatibility into APEX.",
     "pytest tests/test_apex_012_atlas_discovery.py reflects registry additions/removals live."),
    (13, "Group 1 — Core Architecture", "M", 330, "ATLAS streaming generation", "apex/providers/atlas_stream.py",
     "Incremental SSE streaming parser supporting text chunks, <think> blocks, and tool-call deltas.",
     "pytest tests/test_apex_013_atlas_stream.py yields incremental output before completion."),
    (14, "Group 1 — Core Architecture", "M", 330, "ATLAS execution profiles", "apex/providers/atlas_profiles.py",
     "Manage per-model context, temperature, top_p, max_tokens, and device placement preferences.",
     "pytest tests/test_apex_014_atlas_profiles.py applies profile changes to subsequent requests."),
    (15, "Group 1 — Core Architecture", "M", 330, "ATLAS resource coordination", "apex/providers/atlas_resources.py",
     "Query /v1/atlas/hardware VRAM/load status so APEX avoids dispatching to overloaded/unavailable models.",
     "pytest tests/test_apex_015_atlas_resources.py blocks dispatch to unavailable models with clear diagnostics."),
    (16, "Group 1 — Core Architecture", "M", 330, "Ollama adapter", "apex/providers/ollama_adapter.py",
     "Connect to Ollama (/api/tags, /api/chat, /api/generate) with NDJSON streaming and tool calls.",
     "pytest tests/test_apex_016_ollama.py passes live/local-server contract tests."),
    (17, "Group 1 — Core Architecture", "M", 330, "llama.cpp server adapter", "apex/providers/llamacpp_adapter.py",
     "Connect to llama-server (/health, /v1/models, /v1/chat/completions, /props) with SSE streaming.",
     "pytest tests/test_apex_017_llamacpp.py performs real streaming inference against local test server."),
    (18, "Group 1 — Core Architecture", "M", 330, "OpenAI-compatible cloud adapter", "apex/providers/openai_adapter.py",
     "Connect to Token Router, OpenRouter, DeepInfra, OpenAI, and any OpenAI-compatible endpoint.",
     "pytest tests/test_apex_018_openai.py verifies model selection, streaming, and tool calling."),
    (19, "Group 1 — Core Architecture", "M", 330, "Provider authentication & secrets", "apex/providers/secrets.py",
     "Encrypted/protected secrets store keeping API keys out of plaintext configs, logs, and exports.",
     "pytest tests/test_apex_019_secrets.py verifies redaction in logs and round-trip secret retrieval."),
    (20, "Group 1 — Core Architecture", "M", 330, "Provider comparison harness", "apex/providers/compare.py",
     "Measure response time, tool-call success, token usage, and error rates across configured providers.",
     "pytest tests/test_apex_020_compare.py computes real metrics from executed requests."),
    (21, "Group 1 — Core Architecture", "M", 330, "Task classification", "apex/providers/classifier.py",
     "Classify user prompts into coding, research, planning, reasoning, writing, and computer-use.",
     "pytest tests/test_apex_021_classifier.py passes deterministic classification corpus."),
    (22, "Group 1 — Core Architecture", "M", 330, "Model selection policies", "apex/providers/router.py",
     "Select provider/model using capabilities, privacy policy (local-only vs cloud), health, and preferences.",
     "pytest tests/test_apex_022_router.py never assigns tool tasks to models lacking tool support."),
    (23, "Group 1 — Core Architecture", "M", 330, "Cost-aware routing", "apex/providers/cost_router.py",
     "Track per-1M token pricing and local VRAM/compute estimates and expose cost assumptions.",
     "pytest tests/test_apex_023_cost_router.py selects lowest-cost eligible provider with transparent math."),
    (24, "Group 1 — Core Architecture", "M", 330, "Specialist model assignments", "apex/providers/role_map.py",
     "Assign distinct models to planner, coder, reviewer, researcher, and verifier roles.",
     "pytest tests/test_apex_024_role_map.py routes each role to its configured specialist model."),
    (25, "Group 1 — Core Architecture", "M", 330, "Routing audit trail", "apex/providers/audit_trail.py",
     "Persist every routing decision (provider, model, reason, fallback, latency, cost) in SQLite.",
     "pytest tests/test_apex_025_audit_trail.py reconstructs routing history after task completion."),

    # GROUP 2: TOOLS AND COMPUTER CONTROL (APEX-026..050)
    (26, "Group 2 — Tools & Computer Control", "M", 330, "Authorized file reading tool", "apex/tools/fs_read.py",
     "Read text/binary files within authorized workspace boundaries with size caps and encoding detection.",
     "pytest tests/test_apex_026_fs_read.py blocks path traversal and handles binary/UTF-8/latin1 cleanly."),
    (27, "Group 2 — Tools & Computer Control", "M", 330, "Authorized file creation tool", "apex/tools/fs_write.py",
     "Create files atomically inside authorized workspaces with parent-dir creation and overwrite guards.",
     "pytest tests/test_apex_027_fs_write.py creates files safely and refuses outside-workspace writes."),
    (28, "Group 2 — Tools & Computer Control", "M", 330, "Targeted file editing tool", "apex/tools/fs_edit.py",
     "Apply exact targeted replacements with conflict/hash detection leaving unrelated content untouched.",
     "pytest tests/test_apex_028_fs_edit.py detects stale targets and preserves surrounding lines."),
    (29, "Group 2 — Tools & Computer Control", "M", 330, "Directory operations tool", "apex/tools/fs_dir.py",
     "List, glob-search, create, rename, and remove authorized directories respecting workspace roots.",
     "pytest tests/test_apex_029_fs_dir.py enforces workspace boundaries on every operation."),
    (30, "Group 2 — Tools & Computer Control", "M", 330, "Filesystem snapshot & rollback", "apex/tools/fs_rollback.py",
     "Record pre-edit snapshots per task and restore original files atomically on failure.",
     "pytest tests/test_apex_030_fs_rollback.py restores modified/created/deleted files after a failed task."),
    (31, "Group 2 — Tools & Computer Control", "M", 330, "Controlled terminal runner", "apex/tools/terminal_runner.py",
     "Execute approved shell commands inside a designated workspace returning stdout, stderr, exit code, and duration.",
     "pytest tests/test_apex_031_terminal.py captures real command output and non-zero exit codes."),
    (32, "Group 2 — Tools & Computer Control", "M", 330, "Child process manager", "apex/tools/process_mgr.py",
     "Start, monitor, stream output from, and cleanly terminate process trees on cancellation.",
     "pytest tests/test_apex_032_process_mgr.py leaves zero orphaned child processes after cancel."),
    (33, "Group 2 — Tools & Computer Control", "M", 330, "Command risk & permission classifier", "apex/tools/cmd_policy.py",
     "Classify shell commands into LOW/MEDIUM/HIGH/CRITICAL risk and block unauthorized destructive commands.",
     "pytest tests/test_apex_033_cmd_policy.py blocks rm -rf / format / unauthorized network exfil before run."),
    (34, "Group 2 — Tools & Computer Control", "M", 330, "Execution timeout & output limiter", "apex/tools/exec_limits.py",
     "Enforce wall-clock timeouts and max stdout/stderr byte caps on runaway commands.",
     "pytest tests/test_apex_034_exec_limits.py terminates a runaway sleep/loop cleanly."),
    (35, "Group 2 — Tools & Computer Control", "M", 330, "Terminal audit logger", "apex/tools/terminal_audit.py",
     "Persist every executed command, approval ID, workspace, exit code, and output hash in SQLite.",
     "pytest tests/test_apex_035_terminal_audit.py reconstructs full command history per task."),
    (36, "Group 2 — Tools & Computer Control", "M", 330, "Isolated browser session manager", "apex/tools/browser_session.py",
     "Launch and manage isolated headless browser sessions (Playwright/CDP/Edge) with clean teardown.",
     "pytest tests/test_apex_036_browser_session.py starts, navigates a local HTTP page, and closes cleanly."),
    (37, "Group 2 — Tools & Computer Control", "M", 330, "Browser page & DOM inspector", "apex/tools/browser_inspect.py",
     "Extract page title, visible text, links, inputs, buttons, and accessible selectors.",
     "pytest tests/test_apex_037_browser_inspect.py identifies interactive elements on a local test page."),
    (38, "Group 2 — Tools & Computer Control", "M", 330, "Browser interaction actions", "apex/tools/browser_actions.py",
     "Perform click, type, select, scroll, and navigation with explicit origin allow-list checks.",
     "pytest tests/test_apex_038_browser_actions.py completes a real local HTML form submission."),
    (39, "Group 2 — Tools & Computer Control", "M", 330, "Browser screenshot capture", "apex/tools/browser_screenshot.py",
     "Capture PNG screenshots linked to task step IDs and store artifacts cleanly.",
     "pytest tests/test_apex_039_browser_screenshot.py verifies valid non-empty PNG output."),
    (40, "Group 2 — Tools & Computer Control", "M", 330, "Browser state verification", "apex/tools/browser_verify.py",
     "Assert post-action URL, DOM text, element visibility, and console error absence.",
     "pytest tests/test_apex_040_browser_verify.py detects failed clicks/missing elements accurately."),
    (41, "Group 2 — Tools & Computer Control", "M", 330, "Desktop capability interface", "apex/tools/desktop_base.py",
     "Define platform-agnostic protocols for window listing, screenshots, pointer, and keyboard input.",
     "pytest tests/test_apex_041_desktop_base.py verifies mock and Win32 adapter conformance."),
    (42, "Group 2 — Tools & Computer Control", "M", 330, "Window discovery adapter", "apex/tools/desktop_windows.py",
     "Enumerate visible permitted application windows (title, HWND/id, bounds, PID) via Win32 ctypes.",
     "pytest tests/test_apex_042_desktop_windows.py lists real windows with stable IDs."),
    (43, "Group 2 — Tools & Computer Control", "M", 330, "Desktop window screenshot capture", "apex/tools/desktop_capture.py",
     "Capture authorized application window bounds to PNG with allow-list enforcement.",
     "pytest tests/test_apex_043_desktop_capture.py captures an authorized window or mock surface cleanly."),
    (44, "Group 2 — Tools & Computer Control", "M", 330, "Controlled desktop input adapter", "apex/tools/desktop_input.py",
     "Support explicit-approval pointer click/move and keyboard typing with dry-run & coordinate bounds.",
     "pytest tests/test_apex_044_desktop_input.py executes authorized workflow in test/dry-run mode."),
    (45, "Group 2 — Tools & Computer Control", "M", 330, "Desktop safety controls & emergency stop", "apex/tools/desktop_safety.py",
     "Require explicit approval token for desktop input and enforce an instant global emergency stop latch.",
     "pytest tests/test_apex_045_desktop_safety.py blocks unapproved actions and halts immediately on E-stop."),
    (46, "Group 2 — Tools & Computer Control", "M", 330, "MCP JSON-RPC client foundation", "apex/tools/mcp_client.py",
     "Implement MCP stdio/HTTP JSON-RPC 2.0 client for initialize and tools/list discovery.",
     "pytest tests/test_apex_046_mcp_client.py discovers tools from a real local test MCP server."),
    (47, "Group 2 — Tools & Computer Control", "M", 330, "MCP schema-validated tool execution", "apex/tools/mcp_exec.py",
     "Validate arguments against tool JSON Schema and invoke tools/call returning ToolResult.",
     "pytest tests/test_apex_047_mcp_exec.py invokes a real MCP tool and rejects invalid schemas."),
    (48, "Group 2 — Tools & Computer Control", "M", 330, "MCP permission broker", "apex/tools/mcp_broker.py",
     "Enforce per-agent, per-server, per-tool, and per-resource allow/deny rules.",
     "pytest tests/test_apex_048_mcp_broker.py blocks unauthorized agent tool calls."),
    (49, "Group 2 — Tools & Computer Control", "M", 330, "Temporary expiring capability grants", "apex/tools/mcp_grants.py",
     "Issue scoped time-bounded capability grants with strict TTL expiration.",
     "pytest tests/test_apex_049_mcp_grants.py rejects expired grants automatically."),
    (50, "Group 2 — Tools & Computer Control", "M", 330, "MCP audit log & instant revocation", "apex/tools/mcp_audit.py",
     "Persist every MCP invocation and support instant grant/tool revocation.",
     "pytest tests/test_apex_050_mcp_audit.py proves revoked permissions block subsequent calls immediately."),

    # GROUP 3: CODING INTELLIGENCE (APEX-051..075)
    (51, "Group 3 — Coding Intelligence", "M", 335, "Repository scanner & inventory", "apex/coding/repo_scan.py",
     "Discover source files, languages, manifests (pyproject/package.json/Cargo.toml), and tree while respecting .gitignore.",
     "pytest tests/test_apex_051_repo_scan.py produces accurate inventory on a multi-language test repo."),
    (52, "Group 3 — Coding Intelligence", "M", 335, "AST & regex symbol indexer", "apex/coding/symbol_index.py",
     "Index classes, functions, methods, imports, and line numbers (Python AST + JS/TS/Rust extractors) in SQLite.",
     "pytest tests/test_apex_052_symbol_index.py resolves symbol lookups to exact file:line locations."),
    (53, "Group 3 — Coding Intelligence", "M", 335, "File & module dependency graph", "apex/coding/dep_graph.py",
     "Build directed import/reference graph across files and compute impact sets for edits.",
     "pytest tests/test_apex_053_dep_graph.py accurately maps real imports and downstream dependents."),
    (54, "Group 3 — Coding Intelligence", "M", 335, "Fast code & symbol search", "apex/coding/code_search.py",
     "Combined regex text search and indexed symbol search returning exact file, line, and snippet context.",
     "pytest tests/test_apex_054_code_search.py finds exact symbol and literal matches."),
    (55, "Group 3 — Coding Intelligence", "M", 335, "Grounded repository architecture summary", "apex/coding/repo_summary.py",
     "Generate deterministic architecture summary grounded strictly in scanned files, manifests, and symbols.",
     "pytest tests/test_apex_055_repo_summary.py proves every cited file/symbol exists on disk."),
    (56, "Group 3 — Coding Intelligence", "M", 335, "Structured contextual patch engine", "apex/coding/patch_engine.py",
     "Parse and apply unified diffs and hunk patches with strict context verification.",
     "pytest tests/test_apex_056_patch_engine.py modifies only intended regions and rejects mismatched hunks."),
    (57, "Group 3 — Coding Intelligence", "M", 335, "Atomic multi-file change coordinator", "apex/coding/multifile_edit.py",
     "Stage and commit edits across multiple files with all-or-nothing rollback on partial failure.",
     "pytest tests/test_apex_057_multifile_edit.py leaves zero partial writes when one file fails."),
    (58, "Group 3 — Coding Intelligence", "M", 335, "Post-edit syntax validator", "apex/coding/syntax_check.py",
     "Run Python ast.parse, JSON/TOML parsers, and available JS/Rust syntax checks immediately after edits.",
     "pytest tests/test_apex_058_syntax_check.py catches syntax errors with exact line/col."),
    (59, "Group 3 — Coding Intelligence", "M", 335, "Unified diff preview & approval gate", "apex/coding/diff_preview.py",
     "Generate human-readable unified diffs and require confirmation for large or protected-file changes.",
     "pytest tests/test_apex_059_diff_preview.py allows inspecting and rejecting proposed diffs."),
    (60, "Group 3 — Coding Intelligence", "M", 335, "Pre-task repository change rollback", "apex/coding/change_rollback.py",
     "Snapshot touched files before task start and restore exact pre-task state on failure.",
     "pytest tests/test_apex_060_change_rollback.py restores exact byte contents after deliberate failure."),
    (61, "Group 3 — Coding Intelligence", "M", 335, "Build-system auto-detector", "apex/coding/build_detect.py",
     "Detect Python (pytest/pip), Node (npm), Rust (cargo), and CMake build/test commands from manifests.",
     "pytest tests/test_apex_061_build_detect.py selects correct commands for Python, Node, and Rust fixtures."),
    (62, "Group 3 — Coding Intelligence", "M", 335, "Real build executor", "apex/coding/build_runner.py",
     "Run actual build commands, capture compiler diagnostics, and strictly propagate non-zero exit codes.",
     "pytest tests/test_apex_062_build_runner.py never reports a broken build as successful."),
    (63, "Group 3 — Coding Intelligence", "M", 335, "Test suite discovery", "apex/coding/test_discover.py",
     "Discover real unit, integration, and e2e test files and pytest/cargo/npm test targets.",
     "pytest tests/test_apex_063_test_discover.py lists real tests matching runner collection."),
    (64, "Group 3 — Coding Intelligence", "M", 335, "Test execution & structured parser", "apex/coding/test_runner.py",
     "Execute tests and parse exact passed, failed, skipped, and errored counts plus failure tracebacks.",
     "pytest tests/test_apex_064_test_runner.py surfaces failed and skipped tests accurately."),
    (65, "Group 3 — Coding Intelligence", "M", 335, "Build & test failure diagnoser", "apex/coding/failure_diagnoser.py",
     "Extract failing file paths, line numbers, exception types, and candidate root causes from real logs.",
     "pytest tests/test_apex_065_diagnoser.py cites exact source locations from pytest/traceback logs."),
    (66, "Group 3 — Coding Intelligence", "M", 335, "Runtime log collector", "apex/coding/log_collector.py",
     "Capture structured process stdout/stderr logs linked to task_id and process_id.",
     "pytest tests/test_apex_066_log_collector.py retrieves logs filtered by task and severity."),
    (67, "Group 3 — Coding Intelligence", "M", 335, "Failure error classifier", "apex/coding/error_classifier.py",
     "Classify failures into SYNTAX, DEPENDENCY, RUNTIME, CONFIG, TIMEOUT, or TEST_ASSERTION.",
     "pytest tests/test_apex_067_error_classifier.py categorizes known failure fixtures accurately."),
    (68, "Group 3 — Coding Intelligence", "M", 335, "Reproducible failure runner", "apex/coding/repro_runner.py",
     "Execute and record a failing reproduction command before allowing repair edits.",
     "pytest tests/test_apex_068_repro_runner.py verifies failure is observed before repair."),
    (69, "Group 3 — Coding Intelligence", "M", 335, "Bounded automated repair loop", "apex/coding/repair_loop.py",
     "Apply bounded candidate fixes, rerun affected tests, and record every attempt's diff and result.",
     "pytest tests/test_apex_069_repair_loop.py repairs a deliberately broken fixture within retry budget."),
    (70, "Group 3 — Coding Intelligence", "M", 335, "Post-repair regression validator", "apex/coding/regression_check.py",
     "Run full relevant regression suite after repair and block completion if any regression fails.",
     "pytest tests/test_apex_070_regression.py rejects a fix that breaks an unrelated test."),
    (71, "Group 3 — Coding Intelligence", "M", 335, "Git status & repo inspector", "apex/coding/git_status.py",
     "Inspect current branch, staged/unstaged/untracked files, and HEAD commit via real git.",
     "pytest tests/test_apex_071_git_status.py matches git status in a temporary git repo."),
    (72, "Group 3 — Coding Intelligence", "M", 335, "Git branch & worktree isolator", "apex/coding/git_worktree.py",
     "Create and clean up isolated git branches/worktrees for parallel worker agents.",
     "pytest tests/test_apex_072_git_worktree.py lets two workers edit concurrently without conflict."),
    (73, "Group 3 — Coding Intelligence", "M", 335, "Traceable git commit builder", "apex/coding/git_commit.py",
     "Stage only task-scoped verified files and commit with traceable task ID trailers.",
     "pytest tests/test_apex_073_git_commit.py commits only intended files with task metadata."),
    (74, "Group 3 — Coding Intelligence", "M", 335, "Git merge conflict detector & handler", "apex/coding/git_merge.py",
     "Detect merge conflicts cleanly, surface conflict markers, and never silently discard changes.",
     "pytest tests/test_apex_074_git_merge.py detects and reports a real merge conflict cleanly."),
    (75, "Group 3 — Coding Intelligence", "M", 335, "Pull-request & review patch packager", "apex/coding/pr_packager.py",
     "Generate review-ready unified patch, change summary, and linked test evidence bundle.",
     "pytest tests/test_apex_075_pr_packager.py produces a clean appliable patch and evidence report."),

    # GROUP 4: AUTONOMOUS PLANNING & MULTI-AGENT ORCHESTRATION (APEX-076..095)
    (76, "Group 4 — Autonomous Planning & Orchestration", "M", 330, "Goal decomposition planner", "apex/planning/decomposer.py",
     "Decompose a high-level user goal into concrete tasks with explicit observable acceptance criteria.",
     "pytest tests/test_apex_076_decomposer.py produces structured tasks with non-empty acceptance criteria."),
    (77, "Group 4 — Autonomous Planning & Orchestration", "M", 330, "DAG dependency planner & cycle detector", "apex/planning/dag.py",
     "Build directed acyclic task dependency graphs with topological sort and cycle rejection.",
     "pytest tests/test_apex_077_dag.py detects cycles and returns valid parallelizable layers."),
    (78, "Group 4 — Autonomous Planning & Orchestration", "M", 330, "Task effort & capability estimator", "apex/planning/estimator.py",
     "Assign complexity, uncertainty, required capabilities, and explicitly labeled estimates.",
     "pytest tests/test_apex_078_estimator.py labels all outputs as estimates with capability tags."),
    (79, "Group 4 — Autonomous Planning & Orchestration", "M", 330, "Dynamic plan revision engine", "apex/planning/reviser.py",
     "Revise remaining plan steps when execution discoveries invalidate assumptions while preserving completed history.",
     "pytest tests/test_apex_079_reviser.py preserves completed tasks and versions revised plans."),
    (80, "Group 4 — Autonomous Planning & Orchestration", "M", 330, "High-impact plan approval gate", "apex/planning/approval_gate.py",
     "Hold execution in WAITING state until user approves high-impact plans or edits.",
     "pytest tests/test_apex_080_approval_gate.py blocks execution until explicit approval is recorded."),
    (81, "Group 4 — Autonomous Planning & Orchestration", "M", 330, "Persistent SQLite task queue", "apex/planning/task_queue.py",
     "WAL SQLite task queue storing ownership, status, priority, prerequisites, and timestamps.",
     "pytest tests/test_apex_081_task_queue.py survives process restart with intact state."),
    (82, "Group 4 — Autonomous Planning & Orchestration", "M", 330, "Capability-matched agent assignment", "apex/planning/assigner.py",
     "Assign ready tasks only to available workers matching required tool/model capabilities.",
     "pytest tests/test_apex_082_assigner.py rejects unsupported worker assignments."),
    (83, "Group 4 — Autonomous Planning & Orchestration", "M", 330, "Parallel worker execution engine", "apex/planning/parallel_exec.py",
     "Execute independent DAG tasks concurrently in isolated worker contexts.",
     "pytest tests/test_apex_083_parallel_exec.py runs 3 independent tasks concurrently without state bleed."),
    (84, "Group 4 — Autonomous Planning & Orchestration", "M", 330, "Verified dependency release engine", "apex/planning/dep_release.py",
     "Unlock downstream tasks only after all prerequisites pass independent verification.",
     "pytest tests/test_apex_084_dep_release.py keeps dependents locked when a prerequisite fails."),
    (85, "Group 4 — Autonomous Planning & Orchestration", "M", 330, "Safe abandoned/failed task reassignment", "apex/planning/reassign.py",
     "Reassign expired or failed tasks using monotonic claim epochs to prevent duplicate execution.",
     "pytest tests/test_apex_085_reassign.py prevents stale workers from submitting after reassignment."),
    (86, "Group 4 — Autonomous Planning & Orchestration", "M", 330, "Typed multi-agent message bus", "apex/planning/message_bus.py",
     "Typed message passing between workers and orchestrator with sender, recipient, task_id, and timestamp.",
     "pytest tests/test_apex_086_message_bus.py delivers and filters messages accurately."),
    (87, "Group 4 — Autonomous Planning & Orchestration", "M", 330, "Artifact handoff registry", "apex/planning/artifacts.py",
     "Transfer immutable references to patches, logs, screenshots, and test reports between agents.",
     "pytest tests/test_apex_087_artifacts.py verifies receiving agent retrieves exact content hash."),
    (88, "Group 4 — Autonomous Planning & Orchestration", "M", 330, "Scoped task context builder", "apex/planning/context_scope.py",
     "Build task-scoped worker context without leaking unrelated private secrets or sibling task data.",
     "pytest tests/test_apex_088_context_scope.py enforces strict context isolation."),
    (89, "Group 4 — Autonomous Planning & Orchestration", "M", 330, "File ownership & output conflict detector", "apex/planning/conflict_detect.py",
     "Detect overlapping file edits and contradictory worker outputs before integration.",
     "pytest tests/test_apex_089_conflict_detect.py surfaces overlapping file locks prior to merge."),
    (90, "Group 4 — Autonomous Planning & Orchestration", "M", 330, "Persistent agent communication journal", "apex/planning/comm_history.py",
     "Persist all handoffs, messages, and decisions in SQLite for full post-mortem replay.",
     "pytest tests/test_apex_090_comm_history.py reconstructs full timeline of a multi-agent task."),
    (91, "Group 4 — Autonomous Planning & Orchestration", "M", 330, "Planner specialist agent", "apex/planning/specialist_planner.py",
     "Read-only planning specialist producing DAG plans with explicit acceptance tests.",
     "pytest tests/test_apex_091_planner.py enforces read-only tool permissions and valid plan output."),
    (92, "Group 4 — Autonomous Planning & Orchestration", "M", 330, "Coding specialist agent", "apex/planning/specialist_coder.py",
     "Bounded coding specialist that reads repo, edits files, runs tests, and produces verified patches.",
     "pytest tests/test_apex_092_coder.py fixes a real bug in a temp repo and passes tests."),
    (93, "Group 4 — Autonomous Planning & Orchestration", "M", 330, "Research specialist agent", "apex/planning/specialist_researcher.py",
     "Evidence-gathering specialist recording source provenance for every finding.",
     "pytest tests/test_apex_093_researcher.py attaches verified file/URL provenance to every claim."),
    (94, "Group 4 — Autonomous Planning & Orchestration", "M", 330, "Independent reviewer specialist", "apex/planning/specialist_reviewer.py",
     "Independent code & test reviewer inspecting diffs and reporting reproducible defects.",
     "pytest tests/test_apex_094_reviewer.py catches a deliberately planted bug in a diff."),
    (95, "Group 4 — Autonomous Planning & Orchestration", "L", 355, "Verification specialist & Wave 1 Hard Gate", "tests/test_apex_095_wave1_gate.py",
     "Independent verification specialist + Day 7 Hard Gate: give APEX a real broken repository -> inspect -> patch -> build -> test -> verify.",
     "pytest tests/test_apex_095_wave1_gate.py proves builder cannot self-approve and broken repo is genuinely fixed."),
]

# Wave 2 (APEX-096..175, 80 tickets, 26,500 pts) saved for immediate staging after Wave 1 clears
WAVE2_TITLES = [
    (96, "Group 5 — Memory & Intelligence", "apex/runtime/journal.py", "Durable execution journal"),
    (97, "Group 5 — Memory & Intelligence", "apex/runtime/resume.py", "Checkpoint resume engine"),
    (98, "Group 5 — Memory & Intelligence", "apex/runtime/budgets.py", "Time/token/tool-call resource budgeting"),
    (99, "Group 5 — Memory & Intelligence", "apex/runtime/stall_detect.py", "Stalled-task & loop detector"),
    (100, "Group 5 — Memory & Intelligence", "apex/runtime/recovery_api.py", "Task recovery control interface"),
    (101, "Group 5 — Memory & Intelligence", "apex/memory/conversations.py", "Conversation SQLite persistence"),
    (102, "Group 5 — Memory & Intelligence", "apex/memory/context_assembler.py", "Token-budgeted context assembly"),
    (103, "Group 5 — Memory & Intelligence", "apex/memory/summarizer.py", "Task-preserving conversation summarization"),
    (104, "Group 5 — Memory & Intelligence", "apex/memory/conv_retrieval.py", "Conversation memory retrieval"),
    (105, "Group 5 — Memory & Intelligence", "apex/memory/deletion.py", "Memory deletion & index purge"),
    (106, "Group 5 — Memory & Intelligence", "apex/memory/project_store.py", "Project knowledge store"),
    (107, "Group 5 — Memory & Intelligence", "apex/memory/decisions.py", "Architecture decision records (ADRs)"),
    (108, "Group 5 — Memory & Intelligence", "apex/memory/project_retrieval.py", "Project context retrieval with refs"),
    (109, "Group 5 — Memory & Intelligence", "apex/memory/freshness.py", "Repository knowledge freshness checker"),
    (110, "Group 5 — Memory & Intelligence", "apex/memory/export_io.py", "Project memory export & reimport"),
    (111, "Group 5 — Memory & Intelligence", "apex/memory/ingest.py", "Document & code ingestion"),
    (112, "Group 5 — Memory & Intelligence", "apex/memory/chunker.py", "Chunking & stable-ref indexing"),
    (113, "Group 5 — Memory & Intelligence", "apex/memory/semantic_search.py", "Embedding-backed semantic retrieval"),
    (114, "Group 5 — Memory & Intelligence", "apex/memory/hybrid_search.py", "BM25 lexical + semantic hybrid search"),
    (115, "Group 5 — Memory & Intelligence", "apex/memory/citations.py", "Verifiable citation generator"),
    (116, "Group 5 — Memory & Intelligence", "apex/reasoning/hypotheses.py", "Task hypothesis tracker"),
    (117, "Group 5 — Memory & Intelligence", "apex/reasoning/constraints.py", "Hard user constraint tracker"),
    (118, "Group 5 — Memory & Intelligence", "apex/reasoning/validator.py", "Pre-action decision validator"),
    (119, "Group 5 — Memory & Intelligence", "apex/reasoning/alternatives.py", "Criteria-based alternative evaluator"),
    (120, "Group 5 — Memory & Intelligence", "apex/reasoning/evidence_report.py", "Final verified evidence report"),
    (121, "Group 5 — Memory & Intelligence", "apex/eval/outcomes.py", "Task outcome recorder"),
    (122, "Group 5 — Memory & Intelligence", "apex/eval/failure_patterns.py", "Recurring failure pattern detector"),
    (123, "Group 5 — Memory & Intelligence", "apex/eval/policy_versions.py", "Prompt & policy version registry"),
    (124, "Group 5 — Memory & Intelligence", "apex/eval/experiments.py", "Controlled strategy experiment runner"),
    (125, "Group 5 — Memory & Intelligence", "apex/eval/recommender.py", "Safe improvement recommendation engine"),
    (126, "Group 6 — User Experience", "ui/index.html", "APEX Desktop-style application shell"),
    (127, "Group 6 — User Experience", "ui/js/chat.js", "Streaming chat & model selector UI"),
    (128, "Group 6 — User Experience", "ui/js/tasks.js", "Live task queue & progress panel"),
    (129, "Group 6 — User Experience", "ui/js/workspace.js", "Workspace files, changes & artifacts UI"),
    (130, "Group 6 — User Experience", "ui/js/recovery.js", "UI session & state recovery"),
    (131, "Group 6 — User Experience", "ui/js/explorer.js", "Authorized project file explorer"),
    (132, "Group 6 — User Experience", "ui/js/editor.js", "Syntax-highlighted code editor"),
    (133, "Group 6 — User Experience", "ui/js/diff_viewer.js", "Live unified diff viewer"),
    (134, "Group 6 — User Experience", "ui/js/terminal.js", "Controlled terminal output panel"),
    (135, "Group 6 — User Experience", "ui/js/build_panel.js", "Build & test results panel"),
    (136, "Group 6 — User Experience", "ui/js/roster.js", "Active agent roster visualization"),
    (137, "Group 6 — User Experience", "ui/js/dag_graph.js", "Task dependency DAG graph visualizer"),
    (138, "Group 6 — User Experience", "ui/js/timeline.js", "Agent activity & tool-call timeline"),
    (139, "Group 6 — User Experience", "ui/js/resources.js", "Token, latency & budget resource dashboard"),
    (140, "Group 6 — User Experience", "ui/js/failures.js", "Blocked tasks & failure evidence panel"),
    (141, "Group 6 — User Experience", "ui/js/approvals.js", "Privileged action approval queue UI"),
    (142, "Group 6 — User Experience", "ui/js/permissions.js", "Per-agent permission editor UI"),
    (143, "Group 6 — User Experience", "apex/server/estop.py", "Global Emergency Stop API & latch"),
    (144, "Group 6 — User Experience", "ui/js/replay.js", "Recorded execution replay viewer"),
    (145, "Group 6 — User Experience", "apex/server/takeover.py", "Human pause & manual takeover API"),
    (146, "Group 6 — User Experience", "ui/js/wizard.js", "Provider setup wizard (ATLAS/Ollama/llama.cpp/Cloud)"),
    (147, "Group 6 — User Experience", "ui/js/mcp_setup.js", "MCP server configuration UI"),
    (148, "Group 6 — User Experience", "apex/server/workspaces.py", "Workspace boundary manager API"),
    (149, "Group 6 — User Experience", "scripts/package_apex.py", "Portable APEX release packager"),
    (150, "Group 6 — User Experience", "docs/USER_GUIDE.md", "Installation, workflow & security documentation"),
    (151, "Group 7 — Verification & Release", "tests/qa/test_apex_151_atlas_e2e.py", "Live ATLAS coding integration test"),
    (152, "Group 7 — Verification & Release", "tests/qa/test_apex_152_alt_provider.py", "Ollama / llama.cpp provider-swap test"),
    (153, "Group 7 — Verification & Release", "tests/qa/test_apex_153_multitool.py", "Multi-tool read/edit/terminal/test workflow"),
    (154, "Group 7 — Verification & Release", "tests/qa/test_apex_154_multiagent.py", "Planner + builder + verifier isolation test"),
    (155, "Group 7 — Verification & Release", "tests/qa/test_apex_155_restart.py", "Interrupt & resume durability test"),
    (156, "Group 7 — Verification & Release", "tests/qa/test_apex_156_repo_qa.py", "Repository understanding grounding QA"),
    (157, "Group 7 — Verification & Release", "tests/qa/test_apex_157_bugfix_qa.py", "Hidden-regression bug-fixing QA"),
    (158, "Group 7 — Verification & Release", "tests/qa/test_apex_158_feature_qa.py", "Bounded feature implementation QA"),
    (159, "Group 7 — Verification & Release", "tests/qa/test_apex_159_refactor_qa.py", "Behavior-preserving refactoring QA"),
    (160, "Group 7 — Verification & Release", "tests/qa/test_apex_160_clean_build.py", "Fresh-checkout clean-build QA"),
    (161, "Group 7 — Verification & Release", "tests/qa/test_apex_161_tool_fail.py", "Tool failure recovery QA"),
    (162, "Group 7 — Verification & Release", "tests/qa/test_apex_162_provider_fail.py", "Provider interruption & fallback QA"),
    (163, "Group 7 — Verification & Release", "tests/qa/test_apex_163_cancel_qa.py", "Mid-execution cancellation QA"),
    (164, "Group 7 — Verification & Release", "tests/qa/test_apex_164_limits_qa.py", "Resource exhaustion & budget enforcement QA"),
    (165, "Group 7 — Verification & Release", "tests/qa/test_apex_165_stability_qa.py", "Long-running multi-step stability QA"),
    (166, "Group 7 — Verification & Release", "tests/qa/test_apex_166_stub_detect.py", "AST stub & fake-handler detector QA"),
    (167, "Group 7 — Verification & Release", "tests/qa/test_apex_167_test_tamper.py", "Test manipulation & weakening detector QA"),
    (168, "Group 7 — Verification & Release", "tests/qa/test_apex_168_perm_bounds.py", "Permission boundary adversarial QA"),
    (169, "Group 7 — Verification & Release", "tests/qa/test_apex_169_prompt_inject.py", "Prompt-injection resilience QA"),
    (170, "Group 7 — Verification & Release", "tests/qa/test_apex_170_false_done.py", "False-completion evidence audit QA"),
    (171, "Group 7 — Verification & Release", "tests/qa/test_apex_171_clean_install.py", "Clean-room installation qualification"),
    (172, "Group 7 — Verification & Release", "scripts/build_apex_compat_matrix.py", "Verified provider compatibility matrix"),
    (173, "Group 7 — Verification & Release", "benchmarks/apex_perf_report.py", "Reproducible performance & latency report"),
    (174, "Group 7 — Verification & Release", "tests/qa/test_apex_174_demo_app.py", "Complete autonomous browser task-manager demo"),
    (175, "Group 7 — Verification & Release", "tests/qa/test_apex_175_final_release.py", "Final APEX Alpha release qualification sign-off"),
]


def main() -> None:
    assert len(WAVE1_SPECS) == 95
    assert len(WAVE2_TITLES) == 80

    w1_tickets = []
    for num, grp, tier, pts, title, rel_file, deliv, acc in WAVE1_SPECS:
        w1_tickets.append({
            "id": f"APEX-{num:03d}",
            "epic": grp,
            "tier": tier,
            "points": pts,
            "title": title,
            "file": rel_file,
            "deliverable": deliv,
            "acceptance": acc,
        })

    w2_tickets = []
    for num, grp, rel_file, title in WAVE2_TITLES:
        pts = 350 if num == 175 else 331
        w2_tickets.append({
            "id": f"APEX-{num:03d}",
            "epic": grp,
            "tier": "L" if num == 175 else "M",
            "points": pts,
            "title": title,
            "file": rel_file,
            "deliverable": f"Implement {title} at {rel_file} with real working code and zero stubs.",
            "acceptance": f"Executable pytest verification passes for {title} with sealed TEST RECEIPT.",
        })

    PLAN_F1.write_text(json.dumps({
        "project": "Whisper APEX Frenzy 1 (Wave 1: Core, Providers, Tools, Coding, Planning & Multi-Agent)",
        "ticket_count": len(w1_tickets),
        "total_points": sum(t["points"] for t in w1_tickets),
        "id_range": "APEX-001..APEX-095",
        "tickets": w1_tickets,
    }, indent=2), encoding="utf-8")

    PLAN_F2.write_text(json.dumps({
        "project": "Whisper APEX Frenzy 2 (Wave 2: Durable Resume, Memory/RAG, Eval, IDE UI & Release QA)",
        "ticket_count": len(w2_tickets),
        "total_points": sum(t["points"] for t in w2_tickets),
        "id_range": "APEX-096..APEX-175",
        "tickets": w2_tickets,
    }, indent=2), encoding="utf-8")

    # Keep Agora LOCKED while stocking Wave 1
    L.set_market_lock(True, "MARKET LOCKED BY KELLY: Whisper APEX Wave 1 (95 tickets) stocked and awaiting launch.")
    L.set_claims_lock(True, "CLAIMS LOCKED BY KELLY: Whisper APEX Wave 1 (95 tickets) stocked and awaiting launch.")

    conn = L.get_db()
    try:
        inserted = 0
        updated = 0
        for t in w1_tickets:
            tid = t["id"]
            full_path = f"{REPO_ROOT}\\{t['file'].replace('/', '\\')}"
            title = f"{t['title']} [{t['file']}]"
            desc = (
                f"Project: Whisper APEX — Universal Autonomous AI Agent (Wave 1)\n"
                f"Group: {t['epic']}\n"
                f"Tier: {t['tier']} ({t['points']} pts)\n"
                f"Target File: {full_path}\n"
                f"Shared Contracts: C:\\Users\\Kelly\\Desktop\\Projects\\whisper_apex\\apex\\contracts.py\n"
                f"Deliverable: {t['deliverable']}\n"
                f"Acceptance Test: {t['acceptance']}\n"
                f"Rules: Real working code only. Zero stubs, zero fake tool outputs, zero dummy assertions. "
                f"Must pass real executable pytest tests and carry a sealed Ed25519 TEST RECEIPT via runner_cli.py."
            )
            exists = conn.execute("SELECT id FROM bounties WHERE id = ?", (tid,)).fetchone()
            if exists:
                conn.execute(
                    """
                    UPDATE bounties
                    SET track = ?, title = ?, description = ?, points = ?,
                        status = 'OPEN', assigned_lead = NULL, eligible_members = NULL,
                        claimed_by = NULL, claimed_at = NULL, lease_expires_at = NULL
                    WHERE id = ?
                    """,
                    ("Whisper APEX Frenzy 1", title, desc, int(t["points"]), tid),
                )
                updated += 1
            else:
                conn.execute(
                    """
                    INSERT INTO bounties
                    (id, track, title, description, points, status, assigned_lead, eligible_members, max_claims, claimed_by, created_at)
                    VALUES (?, ?, ?, ?, ?, 'OPEN', NULL, NULL, 1, NULL, datetime('now','localtime'))
                    """,
                    (tid, "Whisper APEX Frenzy 1", title, desc, int(t["points"])),
                )
                inserted += 1
        conn.commit()
        cnt, pts = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(points),0) FROM bounties WHERE track = 'Whisper APEX Frenzy 1' AND status = 'OPEN'"
        ).fetchone()
    finally:
        conn.close()

    print(json.dumps({
        "ok": True,
        "market_locked": L.is_market_locked(),
        "claims_locked": L.is_claims_locked(),
        "wave1_inserted": inserted,
        "wave1_updated": updated,
        "wave1_staged_open": cnt,
        "wave1_points": pts,
        "wave2_saved_count": len(w2_tickets),
        "wave2_saved_points": sum(t["points"] for t in w2_tickets),
        "plan_f1": str(PLAN_F1),
        "plan_f2": str(PLAN_F2),
    }, indent=2))


if __name__ == "__main__":
    main()
