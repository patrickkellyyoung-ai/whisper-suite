"""WHISP-264: Native `.exe` `build.wh` custom pre-build hook support."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from whisper_lang.cli.main import run_source


@dataclass(frozen=True)
class BuildHookResult:
    ran: bool
    hook_path: Path | None
    generated_files: list[Path]
    output: list[str]


def run_build_hook(project_dir: Path, out_dir: Path | None = None) -> BuildHookResult:
    """Execute `project_dir/build.wh` if present, returning generated files and output."""
    project_dir = Path(project_dir)
    hook_path = project_dir / "build.wh"
    if not hook_path.exists():
        return BuildHookResult(ran=False, hook_path=None, generated_files=[], output=[])

    gen_dir = Path(out_dir) if out_dir is not None else (project_dir / "target" / "generated")
    gen_dir.mkdir(parents=True, exist_ok=True)

    env: dict[str, Any] = {
        "BUILD_PROJECT_DIR": str(project_dir),
        "BUILD_OUT_DIR": str(gen_dir),
    }
    src = hook_path.read_text(encoding="utf-8")
    out, _ = run_source(src, env=env)

    generated: list[Path] = []
    for line in out:
        if line.startswith("wh:emit_const "):
            # Format: wh:emit_const <filename> <key>=<value>
            rest = line[len("wh:emit_const "):].strip()
            parts = rest.split(" ", 1)
            if len(parts) == 2 and "=" in parts[1]:
                fname, kv = parts
                k, v = kv.split("=", 1)
                target = gen_dir / fname.strip()
                target.write_text(f'pub const {k.strip()}: &str = "{v.strip()}";\n', encoding="utf-8")
                generated.append(target)

    return BuildHookResult(ran=True, hook_path=hook_path, generated_files=generated, output=out)
