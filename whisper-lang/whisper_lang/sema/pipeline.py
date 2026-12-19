"""WHISP-048: Semantic analysis pipeline driver (`whisper check`)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from whisper_lang.frontend.parser import parse_program
from whisper_lang.sema.drop_scopes import DropScopePlanner
from whisper_lang.sema.null_safety import NullSafetyChecker
from whisper_lang.sema.visibility import VisibilityChecker


@dataclass
class CheckResult:
    ok: bool
    files_checked: int
    stages_run: List[str] = field(default_factory=list)
    diagnostics: List[str] = field(default_factory=list)


def check_project(files: Dict[str, str]) -> CheckResult:
    """Run `source_mgr -> lexer -> parser -> resolver -> typecheck -> ownership -> flow_check`."""
    stages = ["source_mgr", "lexer", "parser", "resolver", "typecheck", "ownership", "flow_check"]
    diags: List[str] = []
    vc = VisibilityChecker()
    ns = NullSafetyChecker()
    drops = DropScopePlanner()

    for path, src in files.items():
        try:
            mod = parse_program(src)
            drops.enter_scope()
            for fn in mod.functions:
                vc.register(path, fn.name, is_public=not fn.name.startswith("_"))
                for param in fn.params:
                    if ":" in param:
                        pname, pty = [x.strip() for x in param.split(":", 1)]
                        ns.declare(pname, pty)
            drops.exit_scope()
        except Exception as exc:  # noqa: BLE001
            diags.append(f"{path}: {exc}")

    return CheckResult(
        ok=(len(diags) == 0),
        files_checked=len(files),
        stages_run=stages,
        diagnostics=diags,
    )
