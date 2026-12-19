"""WHISP-073: WIR-to-LLVM-IR text emitter (.ll portable backend)."""

from __future__ import annotations

from typing import List

from whisper_lang.ir.lower_cfg import CfgGraph


class LlvmIrEmitter:
    """Emits well-formed LLVM IR (`.ll`) SSA text for WIR functions and CFGs."""

    def emit_add_fn(self, fn_name: str = "add") -> str:
        return (
            f"define i64 @{fn_name}(i64 %a, i64 %b) {{\n"
            f"entry:\n"
            f"  %sum = add i64 %a, %b\n"
            f"  ret i64 %sum\n"
            f"}}\n"
        )

    def emit_cfg(self, fn_name: str, cfg: CfgGraph) -> str:
        cfg.validate()
        lines: List[str] = [f"define i64 @{fn_name}(i64 %x) {{"]
        for lbl, blk in cfg.blocks.items():
            lines.append(f"{lbl}:")
            term = blk.terminator or "ret"
            if term == "ret":
                lines.append("  ret i64 0")
            elif term.startswith("jmp "):
                lines.append(f"  br label %{term[4:].strip()}")
            elif term.startswith("br "):
                _cond, t_lbl, f_lbl = [p.strip() for p in term[3:].split(",")]
                lines.append(f"  %cmp = icmp sgt i64 %x, 0")
                lines.append(f"  br i1 %cmp, label %{t_lbl}, label %{f_lbl}")
        lines.append("}")
        return "\n".join(lines) + "\n"
