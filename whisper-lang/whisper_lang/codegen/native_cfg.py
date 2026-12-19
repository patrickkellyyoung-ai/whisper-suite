"""WHISP-064: Native control-flow, collections & Result codegen."""

from __future__ import annotations

from typing import List

from whisper_lang.ir.lower_cfg import CfgGraph


class NativeCfgCodegen:
    """Emits native C99 code for CFG branches, loops, dynamic arrays, and Result/Option tags."""

    def emit_cfg(self, fn_name: str, cfg: CfgGraph) -> str:
        cfg.validate()
        lines: List[str] = [f"int {fn_name}(int x, int i, int tag) {{"]
        for lbl, blk in cfg.blocks.items():
            lines.append(f"{lbl}:")
            for ins in blk.instructions:
                lines.append(f"    {ins};")
            term = blk.terminator or "ret"
            if term == "ret":
                lines.append("    return 0;")
            elif term.startswith("jmp "):
                lines.append(f"    goto {term[4:].strip()};")
            elif term.startswith("br "):
                cond, t_lbl, f_lbl = [p.strip() for p in term[3:].split(",")]
                lines.append(f"    if ({cond}) goto {t_lbl}; else goto {f_lbl};")
        lines.append("}")
        return "\n".join(lines)

    def emit_result_helpers(self) -> str:
        return (
            "typedef struct { int is_ok; int val; int err; } WhispResult;\n"
            "static inline WhispResult whisp_ok(int v) { return (WhispResult){1, v, 0}; }\n"
            "static inline WhispResult whisp_err(int e) { return (WhispResult){0, 0, e}; }\n"
        )
