import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from whisper_lang.sema.module_graph import ModuleGraph, ModuleGraphError
from whisper_lang.sema.module_resolver import CircularImportError
from whisper_lang.sema.visibility import VisibilityError


def write(root, name, source):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    return path


def test_real_four_file_tree_relative_imports_and_visibility(tmp_path):
    write(tmp_path, "main.wh", "import app.service as service\n")
    write(tmp_path, "app\\service.wh", "from .util import answer as result\nimport .nested.worker\n")
    write(tmp_path, "app\\util.wh", "pub fn answer():\n    return 42\nfn private():\n    return 1\n")
    write(tmp_path, "app\\nested\\worker.wh", "from ..util import answer\n")
    graph = ModuleGraph([tmp_path])
    assert graph.build_dependency_order("main") == ["app.util", "app.nested.worker", "app.service", "main"]
    assert graph.modules["app.util"].exports == frozenset({"answer"})
    assert graph.modules["app.service"].dependencies == ("app.util", "app.nested.worker")
    write(tmp_path, "app\\service.wh", "from .util import private\n")
    with pytest.raises(VisibilityError, match="private"):
        graph.build_dependency_order("main")
    print("four actual .wh files: nested/relative imports and explicit pub enforcement passed")


def test_cycle_includes_complete_relative_dependency_chain(tmp_path):
    write(tmp_path, "pkg\\a.wh", "import .b\n")
    write(tmp_path, "pkg\\b.wh", "import .c\n")
    write(tmp_path, "pkg\\c.wh", "import .a\n")
    with pytest.raises(CircularImportError, match=r"pkg.a -> pkg.b -> pkg.c -> pkg.a"):
        ModuleGraph([tmp_path]).build_dependency_order("pkg.a")


def test_package_initializers_relative_children_and_public_structs(tmp_path):
    write(tmp_path, "pkg\\__init__.wh", "from . import api\n")
    write(tmp_path, "pkg\\api.wh", "from .model import Model\n")
    write(tmp_path, "pkg\\model.wh", "pub struct Model:\n    value: int\n")
    graph = ModuleGraph([tmp_path])
    assert graph.build_dependency_order("pkg") == ["pkg.model", "pkg.api", "pkg"]
    assert graph.modules["pkg.model"].exports == frozenset({"Model"})


def test_namespace_relative_imports_aliases_comments_and_strings(tmp_path):
    write(tmp_path, "pkg\\main.wh",
          '# import missing\nlet s = "import absent"\nfrom . import worker as w\n'
          'from .worker import get, also as other\n')
    write(tmp_path, "pkg\\worker.wh", "pub fn get() { return 1 }\npub fn also() { return 2 }\n")
    graph = ModuleGraph([tmp_path])
    assert graph.build_dependency_order("pkg.main") == ["pkg.worker", "pkg.main"]
    assert graph.modules["pkg.main"].dependencies == ("pkg.worker",)


def test_ordered_roots_missing_modules_and_ambiguous_package_errors(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    write(first, "main.wh", "import shared\n")
    expected = write(second, "shared.wh", "pub let value = 2\n")
    graph = ModuleGraph([first, second])
    assert graph.build_dependency_order("main") == ["shared", "main"]
    assert graph.modules["shared"].path == expected.resolve()
    write(first, "shared.wh", "pub let value = 1\n")
    assert graph.resolve_module_path("shared").parent == first
    write(first, "shared\\__init__.wh", "")
    with pytest.raises(ModuleGraphError, match="Ambiguous"):
        graph.build_dependency_order("main")
    with pytest.raises(FileNotFoundError, match="absent"):
        graph.resolve_module_path("absent")


def test_invalid_relative_escapes_malformed_imports_and_undefined_exports(tmp_path):
    graph = ModuleGraph([tmp_path])
    for source, message in [
        ("import ..escape\n", "escapes"),
        ("from missing import thing\n", "not found"),
        ("import foo as\n", "malformed"),
        ("import foo bar\n", "malformed"),
        ("from .util other import good\n", "malformed"),
        ("from .util import\n", "malformed"),
        ("from .util import missing\n", "no symbol"),
    ]:
        write(tmp_path, "pkg\\main.wh", source)
        write(tmp_path, "pkg\\util.wh", "pub let good = 1\n")
        with pytest.raises((ModuleGraphError, FileNotFoundError), match=message):
            graph.build_dependency_order("pkg.main")
    for name in ("..escape", "a..b", "a\\b", "a/b"):
        with pytest.raises(ModuleGraphError):
            graph.resolve_module_path(name)


def test_stdlib_is_external_and_rebuilding_graph_does_not_keep_stale_nodes(tmp_path):
    write(tmp_path, "main.wh", "from math import sqrt\n")
    graph = ModuleGraph([tmp_path])
    assert graph.build_dependency_order("main") == ["math", "main"]
    write(tmp_path, "main.wh", "pub let fresh = 3\n")
    assert graph.build_dependency_order("main") == ["main"]
    assert graph.modules["main"].dependencies == ()
    assert graph.modules["main"].exports == frozenset({"fresh"})
