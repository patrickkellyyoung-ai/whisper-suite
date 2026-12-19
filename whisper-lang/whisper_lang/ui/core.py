"""WHISP-536: std.ui core - declarative component tree & virtual-DOM reconciler.

Elements are built with :func:`h` (hyperscript style), function
components are plain callables returning elements, :func:`render_html`
resolves components and escapes all text/attributes, and
:func:`diff` / :func:`apply_patches` implement keyed reconciliation:

>>> tree = h("ul", None,
...          h("li", {"key": "a"}, "one"),
...          h("li", {"key": "b"}, "two"))
... patches = diff(tree, h("ul", None,
...                        h("li", {"key": "b"}, "2"),
...                        h("li", {"key": "a"}, "one")))
... apply_patches(tree, patches) == h("ul", None, ...)   # True

Patch kinds: ``props`` (set/unset), ``text``, ``replace``,
``insert``, ``remove``, ``move`` (keyed reorders).  Applying the
patches from ``diff(old, new)`` to ``old`` always yields ``new`` -
the acceptance tests assert this invariant across inserts, removes,
reorders, prop changes, and nested edits.  :class:`Renderer` keeps
the current tree and returns the patches for each render.
"""
from __future__ import annotations

import html
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Union

__all__ = ["VNode", "h", "text", "render_html", "diff", "apply_patches",
           "Patch", "Renderer", "VOID_TAGS"]

VOID_TAGS = frozenset({"area", "base", "br", "col", "embed", "hr", "img",
                       "input", "link", "meta", "source", "track", "wbr"})

NodeChild = Union["VNode", str]


@dataclass(frozen=True)
class VNode:
    tag: Any                      # str element name, or callable component
    props: dict = field(default_factory=dict)
    children: tuple = ()
    key: Optional[str] = None

    def __post_init__(self):
        object.__setattr__(self, "props", dict(self.props or {}))
        kids: list = []

        def add(child):
            if isinstance(child, (list, tuple)):
                for c in child:
                    add(c)
            elif child is None or isinstance(child, bool):
                return
            elif isinstance(child, VNode):
                kids.append(child)
            else:
                kids.append(str(child))

        for child in self.children or ():
            add(child)
        object.__setattr__(self, "children", tuple(kids))


def h(tag, props=None, *children, key=None) -> VNode:
    """Create an element/component node. `key` may also ride in props."""
    props = dict(props or {})
    if key is None and "key" in props:
        key = props.pop("key")
    flat: list = []
    for child in children:
        if isinstance(child, (list, tuple)):
            flat.extend(child)
        else:
            flat.append(child)
    return VNode(tag, props, tuple(flat), key)


def text(value) -> str:
    return str(value)


# --------------------------------------------------------------------------
# rendering
# --------------------------------------------------------------------------
def _resolve(node) -> VNode:
    """Expand function components until the root is a plain element."""
    while isinstance(node, VNode) and callable(node.tag):
        produced = node.tag({**node.props, "children": node.children})
        if isinstance(produced, (str, int, float)):
            produced = VNode("span", {}, (str(produced),))
        node = produced
    return node


def _attr_name(name: str) -> str:
    return {"className": "class", "htmlFor": "for"}.get(name, name)


def _render_attrs(props: dict) -> str:
    parts = []
    for name, value in props.items():
        if name == "key" or callable(value):
            continue
        attr = _attr_name(name)
        if value is True:
            parts.append(f" {attr}")
        elif value is False or value is None:
            continue
        elif name == "style" and isinstance(value, dict):
            css = "; ".join(f"{k}: {v}" for k, v in value.items())
            parts.append(f' {attr}="{html.escape(css, quote=True)}"')
        else:
            parts.append(f' {attr}="{html.escape(str(value), quote=True)}"')
    return "".join(parts)


def render_html(node) -> str:
    """Render a tree to an HTML string (components resolved, escaped)."""
    if isinstance(node, str):
        return html.escape(node, quote=False)
    if not isinstance(node, VNode):
        return html.escape(str(node), quote=False)
    node = _resolve(node)
    if not isinstance(node.tag, str):
        raise TypeError(f"component did not resolve to an element: {node.tag!r}")
    attrs = _render_attrs(node.props)
    if node.tag in VOID_TAGS:
        return f"<{node.tag}{attrs}>"
    inner = "".join(render_html(c) for c in node.children)
    return f"<{node.tag}{attrs}>{inner}</{node.tag}>"


# --------------------------------------------------------------------------
# diffing / patching
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Patch:
    kind: str                     # props|text|replace|insert|remove|move
    path: tuple = ()              # child-index path from the root
    set_props: dict = field(default_factory=dict)
    unset_props: tuple = ()
    new_node: Any = None
    index: int = -1
    from_index: int = -1
    to_index: int = -1


def _is_text(node) -> bool:
    return isinstance(node, str)


def _diff_props(old: VNode, new: VNode, path: tuple, patches: list):
    set_props = {k: v for k, v in new.props.items()
                 if k not in old.props or old.props[k] != v}
    unset = tuple(k for k in old.props if k not in new.props)
    if set_props or unset:
        patches.append(Patch("props", path, set_props=set_props, unset_props=unset))


def _diff_node(old, new, path: tuple, patches: list):
    if _is_text(old) or _is_text(new):
        if _is_text(old) and _is_text(new):
            if old != new:
                patches.append(Patch("text", path, new_node=new))
        else:
            patches.append(Patch("replace", path, new_node=new))
        return
    if old.tag != new.tag or old.key != new.key:
        patches.append(Patch("replace", path, new_node=new))
        return
    _diff_props(old, new, path, patches)
    _diff_children(old.children, new.children, path, patches)


def _match_key(child, used_positions):
    if isinstance(child, VNode):
        return child.key
    return None


def _diff_children(old_children: tuple, new_children: tuple,
                   path: tuple, patches: list):
    # Phase 1: match new children to old children.
    #   keyed by key; unkeyed by order among compatible kinds
    #   (text<->text, element<->element).
    old_by_key: dict = {}
    for idx, child in enumerate(old_children):
        if isinstance(child, VNode) and child.key is not None and child.key not in old_by_key:
            old_by_key[child.key] = idx
    match_old = {}   # new index -> old index
    used_old: set = set()
    unkeyed_old = [i for i, c in enumerate(old_children)
                   if not (isinstance(c, VNode) and c.key is not None)]
    unkeyed_ptr = 0
    for ni, want in enumerate(new_children):
        if isinstance(want, VNode) and want.key is not None:
            oi = old_by_key.get(want.key)
            if oi is not None and oi not in used_old:
                match_old[ni] = oi
                used_old.add(oi)
            continue
        want_text = _is_text(want)
        while unkeyed_ptr < len(unkeyed_old):
            oi = unkeyed_old[unkeyed_ptr]
            unkeyed_ptr += 1
            if oi in used_old:
                continue
            if want_text == _is_text(old_children[oi]):
                match_old[ni] = oi
                used_old.add(oi)
                break

    # Phase 2: removals of unmatched old children (descending indexes),
    # then walk the new list moving/inserting/diffing into place.
    # current entries are [node, old_index_or_None-for-inserted].
    current = [[child, oi] for oi, child in enumerate(old_children)]
    for oi in range(len(old_children) - 1, -1, -1):
        if oi not in used_old:
            patches.append(Patch("remove", path, index=oi))
            current.pop(oi)

    for ni, want in enumerate(new_children):
        oi = match_old.get(ni)
        if oi is None:
            patches.append(Patch("insert", path, new_node=want, index=ni))
            current.insert(ni, [want, None])
            continue
        j = next(k for k, entry in enumerate(current) if entry[1] == oi)
        if j != ni:
            patches.append(Patch("move", path, from_index=j, to_index=ni))
            entry = current.pop(j)
            current.insert(ni, entry)
        _diff_node(current[ni][0], want, path + (ni,), patches)
        current[ni][0] = want


def diff(old, new) -> list:
    """Compute the patch list transforming tree `old` into `new`."""
    patches: list = []
    _diff_node(old, new, (), patches)
    return patches


class _Mutable:
    __slots__ = ("tag", "props", "children", "key", "is_text", "value")

    def __init__(self, node):
        if isinstance(node, str):
            self.is_text, self.value = True, node
            self.tag, self.props, self.children, self.key = None, {}, [], None
        else:
            self.is_text, self.value = False, None
            self.tag, self.props, self.key = node.tag, dict(node.props), node.key
            self.children = [_Mutable(c) for c in node.children]

    def freeze(self):
        if self.is_text:
            return self.value
        return VNode(self.tag, dict(self.props), tuple(c.freeze() for c in self.children), self.key)


def _at(root: _Mutable, path: tuple) -> _Mutable:
    node = root
    for step in path:
        node = node.children[step]
    return node


def apply_patches(tree, patches: list):
    """Apply `diff` patches sequentially; returns the new tree."""
    root = _Mutable(tree)
    for patch in patches:
        if patch.kind == "replace":
            fresh = _Mutable(patch.new_node)
            if not patch.path:
                root = fresh
            else:
                parent = _at(root, patch.path[:-1])
                parent.children[patch.path[-1]] = fresh
        elif patch.kind == "text":
            target = _at(root, patch.path)
            target.value = patch.new_node
        elif patch.kind == "props":
            target = _at(root, patch.path)
            for k in patch.unset_props:
                target.props.pop(k, None)
            target.props.update(patch.set_props)
        elif patch.kind == "insert":
            parent = _at(root, patch.path)
            parent.children.insert(patch.index, _Mutable(patch.new_node))
        elif patch.kind == "remove":
            parent = _at(root, patch.path)
            parent.children.pop(patch.index)
        elif patch.kind == "move":
            parent = _at(root, patch.path)
            node = parent.children.pop(patch.from_index)
            parent.children.insert(patch.to_index, node)
        else:
            raise ValueError(f"unknown patch kind {patch.kind!r}")
    return root.freeze()


class Renderer:
    """Stateful renderer: keeps the current tree, returns patches per render."""

    def __init__(self, initial=None):
        self._tree = initial

    @property
    def tree(self):
        return self._tree

    def render(self, new_tree) -> list:
        if self._tree is None:
            self._tree = new_tree
            return [Patch("replace", (), new_node=new_tree)]
        patches = diff(self._tree, new_tree)
        self._tree = apply_patches(self._tree, patches)
        return patches

    def html(self) -> str:
        return "" if self._tree is None else render_html(self._tree)
