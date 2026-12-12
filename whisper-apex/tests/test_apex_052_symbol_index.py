"""APEX-052: AST & regex symbol indexer — exact file:line lookups.

Builds a small fixture repository with Python, JavaScript/TypeScript, and
Rust sources, indexes it with ``SymbolIndex.build``, and asserts that
class/function/method/import lookups resolve to the exact ``file:line``
locations the sources actually define them at.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from apex.coding.symbol_index import (  # noqa: E402
    SymbolIndex,
    index_repository,
)

FIXTURE = {
    "pkg/__init__.py": "",
    "pkg/models.py": (
        "import os\n"
        "from pathlib import Path\n"
        "\n"
        "class Model:\n"
        "    def __init__(self, name):\n"
        "        self.name = name\n"
        "    def predict(self, x):\n"
        "        return x\n"
        "\n"
        "def train(model):\n"
        "    return model\n"
    ),
    "pkg/utils.py": (
        "import json\n"
        "\n"
        "async def fetch(url):\n"
        "    return url\n"
        "\n"
        "class Cache:\n"
        "    async def get(self, key):\n"
        "        return key\n"
    ),
    "web/app.js": (
        "import { Model } from './models';\n"
        "const MAX = 10;\n"
        "\n"
        "class Controller {\n"
        "  constructor() {}\n"
        "  handle(event) {\n"
        "    return event;\n"
        "  }\n"
        "}\n"
        "\n"
        "function render(node) {\n"
        "  return node;\n"
        "}\n"
    ),
    "web/types.ts": (
        "export interface User {\n"
        "  id: number;\n"
        "}\n"
        "export class Store {\n"
        "  get(id: number) {\n"
        "    return id;\n"
        "  }\n"
        "}\n"
    ),
    "rs/lib.rs": (
        "pub mod models;\n"
        "use std::collections::HashMap;\n"
        "\n"
        "pub struct Config {\n"
        "    pub name: String,\n"
        "}\n"
        "\n"
        "impl Config {\n"
        "    pub fn new(name: &str) -> Self {\n"
        "        Config { name: name.to_string() }\n"
        "    }\n"
        "}\n"
        "\n"
        "pub fn run() -> i32 {\n"
        "    0\n"
        "}\n"
    ),
    "rs/models.rs": (
        "pub enum Kind {\n"
        "    A,\n"
        "    B,\n"
        "}\n"
        "pub fn make() -> Kind {\n"
        "    Kind::A\n"
        "}\n"
    ),
}


@pytest.fixture(scope="module")
def repo(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("apex052")
    for rel, text in FIXTURE.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return root


@pytest.fixture(scope="module")
def idx(repo) -> SymbolIndex:
    return SymbolIndex.build(repo)


# -- Python: exact file:line -------------------------------------------------
def test_python_class_lookup(idx):
    hits = [s for s in idx.lookup("Model") if s.file == "pkg/models.py"]
    assert len(hits) == 1
    assert hits[0].line == 4
    assert hits[0].kind == "class"
    assert idx.resolve("Model") == "pkg/models.py:4"


def test_python_method_has_parent_class(idx):
    hits = idx.lookup("predict")
    assert len(hits) == 1
    assert hits[0].file == "pkg/models.py"
    assert hits[0].line == 7
    assert hits[0].kind == "method"
    assert hits[0].parent == "Model"


def test_python_module_function_is_not_method(idx):
    hits = idx.lookup("train")
    assert len(hits) == 1
    assert hits[0].kind == "function"
    assert hits[0].parent is None
    assert hits[0].line == 10


def test_python_async_function_and_method(idx):
    fetch = idx.lookup("fetch")
    assert len(fetch) == 1
    assert fetch[0].kind == "function"
    assert fetch[0].line == 3
    get = [s for s in idx.lookup("get") if s.file == "pkg/utils.py"]
    assert len(get) == 1
    assert get[0].kind == "method"
    assert get[0].parent == "Cache"
    assert get[0].line == 7


def test_python_imports_indexed(idx):
    names = {s.name for s in idx.symbols_in("pkg/models.py") if s.kind == "import"}
    assert {"os", "Path"} <= names
    os_hits = idx.lookup("os")
    assert os_hits and os_hits[0].line == 1


def test_python_symbols_in_sorted_by_line(idx):
    syms = idx.symbols_in("pkg/models.py")
    lines = [s.line for s in syms]
    assert lines == sorted(lines)


# -- JS/TS: exact file:line ---------------------------------------------------
def test_js_class_and_method(idx):
    ctrl = idx.lookup("Controller")
    assert len(ctrl) == 1
    assert ctrl[0].file == "web/app.js"
    assert ctrl[0].line == 4
    assert ctrl[0].kind == "class"
    handle = idx.lookup("handle")
    assert len(handle) == 1
    assert handle[0].kind == "method"
    assert handle[0].parent == "Controller"
    assert handle[0].line == 6


def test_js_function_and_const(idx):
    render = idx.lookup("render")
    assert len(render) == 1
    assert render[0].kind == "function"
    assert render[0].line == 11
    maxc = idx.lookup("MAX")
    assert len(maxc) == 1
    assert maxc[0].kind == "const"
    assert maxc[0].line == 2


def test_ts_class_method(idx):
    store = [s for s in idx.lookup("Store") if s.file == "web/types.ts"]
    assert len(store) == 1
    assert store[0].line == 4
    get = [s for s in idx.lookup("get") if s.file == "web/types.ts"]
    assert len(get) == 1
    assert get[0].kind == "method"
    assert get[0].parent == "Store"
    assert get[0].line == 5


# -- Rust: exact file:line ---------------------------------------------------
def test_rust_struct_and_impl_method(idx):
    cfg = idx.lookup("Config")
    assert len(cfg) == 1
    assert cfg[0].file == "rs/lib.rs"
    assert cfg[0].line == 4
    assert cfg[0].kind == "struct"
    new = idx.lookup("new")
    assert len(new) == 1
    assert new[0].kind == "fn"
    assert new[0].parent == "Config"
    assert new[0].line == 9


def test_rust_fn_mod_use_enum(idx):
    run = idx.lookup("run")
    assert len(run) == 1
    assert run[0].kind == "fn"
    assert run[0].line == 14
    mods = idx.lookup("models")
    assert any(s.kind == "mod" for s in mods)
    uses = idx.lookup("std::collections::HashMap")
    assert any(s.kind == "use" for s in uses)
    kind = idx.lookup("Kind")
    assert len(kind) == 1
    assert kind[0].kind == "enum"
    assert kind[0].file == "rs/models.rs"
    assert kind[0].line == 1


# -- cross-cutting ------------------------------------------------------------
def test_resolve_returns_none_for_missing(idx):
    assert idx.resolve("NoSuchSymbol") is None


def test_stats_counts_symbols_and_files(idx):
    stats = idx.stats()
    assert stats["symbols"] > 0
    assert stats["files"] >= 6
    assert stats["errors"] == 0
    assert set(stats["by_kind"]) >= {"class", "function", "method", "import"}


def test_index_repository_convenience(repo):
    idx = index_repository(repo)
    assert idx.resolve("Model") == "pkg/models.py:4"
    idx.close()


def test_skips_venv_and_node_modules(tmp_path):
    root = tmp_path / "proj"
    (root / "venv").mkdir(parents=True)
    (root / "node_modules").mkdir(parents=True)
    (root / "venv" / "junk.py").write_text("class Junk:\n    pass\n", encoding="utf-8")
    (root / "node_modules" / "x.js").write_text("class X {}\n", encoding="utf-8")
    (root / "real.py").write_text("class Real:\n    pass\n", encoding="utf-8")
    idx = SymbolIndex.build(root)
    assert idx.lookup("Junk") == []
    assert idx.lookup("X") == []
    assert idx.resolve("Real") == "real.py:1"


def test_main_prints_json(repo, capsys):
    from apex.coding import symbol_index
    rc = symbol_index.main([str(repo)])
    assert rc == 0
    out = capsys.readouterr().out
    assert '"symbols"' in out
    assert '"pkg/models.py:4"' in out or "Model" in out
