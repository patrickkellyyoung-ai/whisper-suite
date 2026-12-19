"""WHISP-053: HIR-to-WIR control-flow & match lowering into basic-block CFGs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class BasicBlock:
    label: str
    instructions: List[str] = field(default_factory=list)
    terminator: Optional[str] = None  # "jmp <lbl>" | "br <cond>, <t>, <f>" | "ret"


@dataclass
class CfgGraph:
    entry: str
    blocks: Dict[str, BasicBlock] = field(default_factory=dict)

    def validate(self) -> None:
        assert self.entry in self.blocks, f"Missing entry block {self.entry}"
        for lbl, blk in self.blocks.items():
            assert blk.terminator is not None, f"Block {lbl} has no terminator"


class CfgLowerer:
    """Lowers if/elif/else, while/for/break/continue, and match into basic-block CFGs."""

    def __init__(self) -> None:
        self._counter = 0

    def _new_label(self, prefix: str) -> str:
        self._counter += 1
        return f"{prefix}_{self._counter}"

    def lower_if_else(self, cond: str, then_ops: List[str], else_ops: List[str]) -> CfgGraph:
        entry = BasicBlock("entry", terminator=f"br {cond}, then_0, else_0")
        then_b = BasicBlock("then_0", instructions=list(then_ops), terminator="jmp merge_0")
        else_b = BasicBlock("else_0", instructions=list(else_ops), terminator="jmp merge_0")
        merge_b = BasicBlock("merge_0", terminator="ret")
        g = CfgGraph(entry="entry", blocks={"entry": entry, "then_0": then_b, "else_0": else_b, "merge_0": merge_b})
        g.validate()
        return g

    def lower_while(self, cond: str, body_ops: List[str], has_break: bool = False) -> CfgGraph:
        hdr = self._new_label("while_hdr")
        body = self._new_label("while_body")
        exit_lbl = self._new_label("while_exit")

        b_entry = BasicBlock("entry", terminator=f"jmp {hdr}")
        b_hdr = BasicBlock(hdr, terminator=f"br {cond}, {body}, {exit_lbl}")
        term = f"jmp {exit_lbl}" if has_break else f"jmp {hdr}"
        b_body = BasicBlock(body, instructions=list(body_ops), terminator=term)
        b_exit = BasicBlock(exit_lbl, terminator="ret")

        g = CfgGraph(entry="entry", blocks={"entry": b_entry, hdr: b_hdr, body: b_body, exit_lbl: b_exit})
        g.validate()
        return g

    def lower_match(self, scrutinee: str, arms: List[Tuple[str, List[str]]], default_ops: List[str]) -> CfgGraph:
        blocks: Dict[str, BasicBlock] = {}
        merge_lbl = self._new_label("match_merge")
        cur_lbl = "entry"

        for idx, (pat, ops) in enumerate(arms):
            arm_lbl = f"arm_{idx}"
            next_lbl = f"check_{idx + 1}" if idx + 1 < len(arms) else "arm_default"
            blocks[cur_lbl] = BasicBlock(cur_lbl, terminator=f"br {scrutinee} == {pat}, {arm_lbl}, {next_lbl}")
            blocks[arm_lbl] = BasicBlock(arm_lbl, instructions=list(ops), terminator=f"jmp {merge_lbl}")
            cur_lbl = next_lbl

        blocks["arm_default"] = BasicBlock("arm_default", instructions=list(default_ops), terminator=f"jmp {merge_lbl}")
        blocks[merge_lbl] = BasicBlock(merge_lbl, terminator="ret")

        g = CfgGraph(entry="entry", blocks=blocks)
        g.validate()
        return g
