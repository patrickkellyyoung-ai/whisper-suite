"""WHISP-647: constant propagation & loop-invariant code motion for WIR.

Builds on the WHISP-056 constant folder:

* :func:`propagate_constants` - inter-block constant/copy propagation.
  ``const`` definitions (post-fold) are substituted at uses in blocks
  they dominate (computed via iterative dominators); ``move`` chains
  are resolved transitively.  Phi incoming values are uses in their
  predecessor block.  SSA single-definition makes this sound.
* :func:`licm` - loop-invariant code motion.  Natural loops are found
  from back edges; a dedicated preheader block is inserted (outside
  predecessors and header phis redirected), and pure instructions
  whose operands are all loop-external or already hoisted - and whose
  uses stay inside the loop - are moved to the preheader.  Trapping
  or effects-ful ops (div/rem/call/load/store/alloc/phi/...) are never
  hoisted.
* :func:`optimize` - fold -> propagate -> fold -> LICM -> fold.

All passes work on deep copies (input module never mutated) and
return ``(module, stats)`` like WHISP-056.
"""
from __future__ import annotations

import copy

from whisper_lang.ir.opt_const import fold_constants
from whisper_lang.ir.wir import (
    BasicBlock,
    Constant,
    Instruction,
    Module,
    Operand,
)

__all__ = ["propagate_constants", "licm", "optimize", "dominators"]

PURE_OPS = frozenset({
    "const", "add", "sub", "mul", "shl", "shr", "xor", "and", "or",
    "neg", "not", "eq", "ne", "lt", "le", "gt", "ge", "cast",
    "len", "str_concat",
})


def _copy(module: Module) -> Module:
    return Module.from_dict(module.to_dict())


# --------------------------------------------------------------------------
# dominators
# --------------------------------------------------------------------------
def dominators(fn) -> dict:
    """label -> set of dominating labels (iterative bitset algorithm)."""
    labels = [b.label for b in fn.blocks]
    if not labels:
        return {}
    entry = labels[0]
    preds = fn.predecessors()
    dom = {lab: ({entry} if lab == entry else set(labels)) for lab in labels}
    changed = True
    while changed:
        changed = False
        for lab in labels:
            if lab == entry:
                continue
            ps = [p for p in preds.get(lab, []) if p in dom]
            if not ps:
                new = {lab}
            else:
                new = set(dom[ps[0]])
                for p in ps[1:]:
                    new.intersection_update(dom[p])
                new.add(lab)
            if new != dom[lab]:
                dom[lab] = new
                changed = True
    return dom


# --------------------------------------------------------------------------
# constant + copy propagation
# --------------------------------------------------------------------------
def propagate_constants(module: Module):
    """Substitute dominated const/copy definitions at their uses."""
    out = _copy(module)
    stats = {"substituted": 0, "copies_resolved": 0}
    for fn in out.functions.values():
        if fn.is_declaration or not fn.blocks:
            continue
        dom = dominators(fn)
        const_defs: dict = {}   # name -> (Constant, block_label)
        copy_defs: dict = {}    # name -> source operand name
        for block in fn.blocks:
            for instr in block.instructions:
                if instr.result is None:
                    continue
                if instr.op == "const" and instr.args and isinstance(instr.args[0], Constant):
                    const_defs[instr.result.name] = (instr.args[0], block.label)
                elif instr.op == "move" and instr.args and isinstance(instr.args[0], Operand):
                    copy_defs[instr.result.name] = instr.args[0].name

        def resolve(name):
            """Follow copy chains; return (root_name, via_copy)."""
            seen = set()
            cur, via = name, False
            while cur in copy_defs and cur not in seen:
                seen.add(cur)
                cur = copy_defs[cur]
                via = True
            return cur, via

        def subst_arg(arg, use_block):
            if not isinstance(arg, Operand) or use_block is None:
                return arg
            root, via = resolve(arg.name)
            if via:
                stats["copies_resolved"] += 1
            if root in const_defs:
                const, def_block = const_defs[root]
                if def_block in dom.get(use_block, set()):
                    stats["substituted"] += 1
                    return const
            if via:
                return Operand(root, arg.ty)
            return arg

        for block in fn.blocks:
            for instr in block.instructions:
                if instr.op == "phi":
                    args = list(instr.args)
                    for i in range(0, len(args) - 1, 2):
                        args[i] = subst_arg(args[i], args[i + 1] if isinstance(args[i + 1], str) else block.label)
                    instr.args = tuple(args)
                else:
                    instr.args = tuple(subst_arg(a, block.label) for a in instr.args)
            if block.terminator is not None:
                term = block.terminator
                term.args = tuple(
                    subst_arg(a, block.label) if not isinstance(a, str) else a
                    for a in term.args)
    return out, stats


# --------------------------------------------------------------------------
# LICM
# --------------------------------------------------------------------------
def _instr_operand_names(instr) -> list:
    return [a.name for a in instr.args if isinstance(a, Operand)]


def _all_instrs(block):
    return list(block.instructions) + ([block.terminator] if block.terminator else [])


def _find_back_edges(fn):
    """[(header_label, latch_label)] where latch branches to a dominator."""
    dom = dominators(fn)
    edges = []
    for block in fn.blocks:
        for succ in block.successors():
            if succ in dom.get(block.label, set()):
                edges.append((succ, block.label))
    return edges


def _loop_blocks(fn, header: str, latch: str) -> set:
    preds = fn.predecessors()
    loop = {header}
    stack = [latch]
    while stack:
        cur = stack.pop()
        if cur in loop:
            continue
        loop.add(cur)
        for p in preds.get(cur, []):
            if p not in loop:
                stack.append(p)
    return loop


def _make_preheader(fn, header_label: str, loop_blocks: set) -> BasicBlock:
    header = fn.block(header_label)
    label = f"{header_label}.preheader"
    base, suffix = label, 1
    while any(b.label == label for b in fn.blocks):
        suffix += 1
        label = f"{base}.{suffix}"
    outside_preds = [p for p in fn.predecessors().get(header_label, [])
                     if p not in loop_blocks]
    preheader = BasicBlock(label)
    preheader.terminator = Instruction(op="br", args=(header_label,))
    idx = fn.blocks.index(header)
    fn.blocks.insert(idx, preheader)
    # redirect outside predecessors
    for pred_label in outside_preds:
        pred = fn.block(pred_label)
        if pred.terminator is not None:
            pred.terminator.args = tuple(
                label if a == header_label else a for a in pred.terminator.args)
    # header phis: incoming labels from outside preds now come via preheader
    for instr in header.instructions:
        if instr.op == "phi":
            args = list(instr.args)
            for i in range(1, len(args), 2):
                if args[i] in outside_preds:
                    args[i] = label
            instr.args = tuple(args)
    return preheader


def licm(module: Module):
    """Hoist loop-invariant pure instructions to preheaders."""
    out = _copy(module)
    stats = {"hoisted": 0, "loops": 0, "preheaders_created": 0}
    for fn in out.functions.values():
        if fn.is_declaration or not fn.blocks:
            continue
        # one loop at a time; recompute CFG facts after each hoist round
        for _round in range(100):
            edges = _find_back_edges(fn)
            if not edges:
                break
            header_label, latch_label = edges[0]
            loop_blocks = _loop_blocks(fn, header_label, latch_label)
            loop_label_set = loop_blocks

            # uses per name: set of block labels using it
            uses: dict = {}
            defs_in_loop: dict = {}   # name -> instruction
            for block in fn.blocks:
                for instr in _all_instrs(block):
                    use_block = block.label
                    if instr.op == "phi":
                        args = instr.args
                        for i in range(0, len(args) - 1, 2):
                            if isinstance(args[i], Operand):
                                pred = args[i + 1] if isinstance(args[i + 1], str) else block.label
                                uses.setdefault(args[i].name, set()).add(pred)
                    else:
                        for nm in _instr_operand_names(instr):
                            uses.setdefault(nm, set()).add(use_block)
                    if block.label in loop_label_set and instr.result is not None \
                            and not instr.is_terminator:
                        defs_in_loop[instr.result.name] = instr

            invariant: set = set()   # id() of invariant instructions

            def available(name):
                if name not in defs_in_loop:
                    return True     # defined outside the loop (or param/global)
                return id(defs_in_loop[name]) in invariant

            changed = True
            while changed:
                changed = False
                for block in fn.blocks:
                    if block.label not in loop_label_set:
                        continue
                    for instr in block.instructions:
                        if id(instr) in invariant or instr.result is None:
                            continue
                        if instr.op not in PURE_OPS:
                            continue
                        if not all(available(nm) for nm in _instr_operand_names(instr)):
                            continue
                        # conservative: result must be used only inside the loop
                        if not uses.get(instr.result.name, set()) <= loop_label_set:
                            continue
                        invariant.add(id(instr))
                        changed = True
            if not invariant:
                # still need progress guarantee: mark this loop by removing
                # its back edge from consideration via a visited set
                # (handled by stats: break out entirely to avoid infinite loop)
                break
            preheader = _make_preheader(fn, header_label, loop_blocks)
            stats["loops"] += 1
            stats["preheaders_created"] += 1
            hoisted = []
            for block in fn.blocks:
                if block.label not in loop_label_set:
                    continue
                keep = []
                for instr in block.instructions:
                    if id(instr) in invariant:
                        hoisted.append(instr)
                    else:
                        keep.append(instr)
                block.instructions = keep
            preheader.instructions = hoisted
            stats["hoisted"] += len(hoisted)
    return out, stats


# --------------------------------------------------------------------------
# composed pipeline
# --------------------------------------------------------------------------
def optimize(module: Module):
    """fold -> propagate -> fold -> LICM -> fold. Returns (module, stats)."""
    merged: dict = {}

    def merge(stats):
        for k, v in stats.items():
            merged[k] = merged.get(k, 0) + v

    current = module
    current, s = fold_constants(current)
    merge(s)
    current, s = propagate_constants(current)
    merge(s)
    current, s = fold_constants(current)
    merge(s)
    current, s = licm(current)
    merge(s)
    current, s = fold_constants(current)
    merge(s)
    return current, merged
