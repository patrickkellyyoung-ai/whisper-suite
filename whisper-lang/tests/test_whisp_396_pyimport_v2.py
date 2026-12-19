"""WHISP-396 acceptance tests: `from py:pkg import a, b` and dotted pyimports.

The namespace tests import real standard-library modules (math, os.path,
xml.etree.ElementTree) and call what they bound; loader-injection tests prove
which module paths a host is asked for; execution tests run real `.wh` text
through the interpreter with the imports installed.
"""

import math
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from whisper_lang.runtime.pyimport_v2 import (  # noqa: E402
    ImportBinding,
    PyImportError,
    PyImportNamespace,
    PyImportRequest,
    execute_wh_with_imports,
    parse_import_line,
    parse_imports,
    split_import_lines,
)


# -------------------------------------------------------------------- parsing
def test_from_py_import_parses_names():
    request = parse_import_line("from py:json import dumps, loads", 7)

    assert isinstance(request, PyImportRequest)
    assert request.kind == "from"
    assert request.module == "json"
    assert request.names == ("dumps", "loads")
    assert request.aliases == {}
    assert request.line == 7 and request.dotted is False


def test_from_py_import_parses_aliases():
    request = parse_import_line("from py:os.path import join as join_paths, basename")

    assert request.module == "os.path" and request.dotted
    assert request.names == ("basename",)
    assert request.aliases == {"join": "join_paths"}


def test_dotted_module_paths_are_accepted():
    request = parse_import_line("from py:xml.etree.ElementTree import parse")
    assert request.module == "xml.etree.ElementTree"
    assert request.dotted and request.names == ("parse",)


@pytest.mark.parametrize(
    "line,module,alias,dotted",
    [
        ("pyimport json", "json", "", False),
        ("pyimport xml.etree.ElementTree", "xml.etree.ElementTree", "", True),
        ("pyimport json as j", "json", "j", False),
        ("import py:os.path as p", "os.path", "p", True),
    ],
)
def test_module_imports_parse(line, module, alias, dotted):
    request = parse_import_line(line)
    assert request.kind == "module"
    assert request.module == module
    assert request.alias == alias
    assert request.dotted is dotted


@pytest.mark.parametrize(
    "line",
    [
        "from py:json import",
        "from py: import dumps",
        "from py:json import *",
        "from py:json dumps",
        "pyimport",
        "from py:json import 1bad",
        "pyimport a.b as",
    ],
)
def test_malformed_imports_raise_helpful_errors(line):
    with pytest.raises(PyImportError) as info:
        parse_import_line(line, 3)
    assert str(info.value)
    assert "line 3" in str(info.value)


def test_wildcard_imports_explain_themselves():
    with pytest.raises(PyImportError, match="list the names you need"):
        parse_import_line("from py:math import *")


@pytest.mark.parametrize("line", ["", "    ", "// comment", "# comment", "fn main():", "    return 1",
                                 "pyimports json"])
def test_non_import_lines_are_left_alone(line):
    assert parse_import_line(line) is None


def test_parse_imports_reports_line_numbers():
    source = "pyimport json\nfn main():\n    from py:math import sqrt\n    return 1\n"
    requests, lines = parse_imports(source)

    assert [r.module for r in requests] == ["json", "math"]
    assert lines == [1, 3]


def test_split_import_lines_preserves_body_lines():
    source = "from py:math import sqrt\n\nfn main():\n    return sqrt(4.0)\n"
    body, requests = split_import_lines(source)

    assert [r.module for r in requests] == ["math"]
    assert body.splitlines()[0] == ""
    assert body.splitlines()[1:] == ["", "fn main():", "    return sqrt(4.0)"]
    assert "from py:" not in body


# ------------------------------------------------------------------ namespace
def test_real_imports_bind_working_names():
    namespace = PyImportNamespace()
    bindings = namespace.bind(parse_import_line("from py:math import sqrt, floor as round_down"))

    assert namespace["sqrt"](81.0) == 9.0
    assert namespace["round_down"](9.9) == 9
    assert {b.name for b in bindings} == {"sqrt", "round_down"}
    assert all(isinstance(b, ImportBinding) for b in bindings)
    assert {b.target for b in bindings} == {"math.sqrt", "math.floor"}
    assert "math" in namespace.modules


def test_dotted_submodule_imports_work():
    namespace = PyImportNamespace()
    namespace.bind(parse_import_line("from py:os.path import join as join_paths, basename"))

    assert namespace["join_paths"]("a", "b") == os.path.join("a", "b")
    assert namespace["basename"](os.path.join("x", "y", "z.txt")) == "z.txt"
    assert "os.path" in namespace.modules


def test_attribute_that_is_a_module_binds_as_submodule():
    namespace = PyImportNamespace()
    (binding,) = namespace.bind(parse_import_line("from py:os import path"))

    assert binding.kind == "submodule"
    assert namespace["path"] is os.path
    assert namespace["path"].basename("/a/b.txt") == "b.txt"


def test_dotted_pyimport_binds_the_root_package():
    namespace = PyImportNamespace()
    (binding,) = namespace.bind(parse_import_line("pyimport xml.etree.ElementTree"))

    assert binding.name == "xml" and binding.kind == "module"
    assert namespace["xml"].__name__ == "xml"
    assert "xml.etree.ElementTree" in namespace.modules
    assert namespace.modules["xml.etree.ElementTree"].__name__ == "xml.etree.ElementTree"


def test_module_alias_binding():
    namespace = PyImportNamespace()
    namespace.bind(parse_import_line("pyimport json as j"))
    assert namespace["j"].dumps({"a": 1}) == '{"a": 1}'


def test_loader_is_asked_for_exact_module_paths():
    asked = []

    def loader(path):
        asked.append(path)
        module = ModuleType(path)
        module.value = path.upper()
        return module

    namespace = PyImportNamespace(loader=loader)
    namespace.bind(parse_import_line("from py:pkg.sub import value"))
    namespace.bind(parse_import_line("pyimport other.deep"))

    assert asked[:2] == ["pkg.sub", "other.deep"]
    assert namespace["value"] == "PKG.SUB"
    assert "other" in namespace


def test_missing_name_suggests_the_real_one_and_reports_the_line():
    with pytest.raises(PyImportError) as info:
        PyImportNamespace().bind(parse_import_line("from py:math import sqr", 12))

    message = str(info.value)
    assert "module `math` has no name `sqr`" in message
    assert "sqrt" in message
    assert "line 12" in message
    assert info.value.line == 12 and info.value.name == "sqr"


def test_missing_module_suggests_a_stdlib_name():
    with pytest.raises(PyImportError) as info:
        PyImportNamespace().bind(parse_import_line("pyimport jason"))

    message = str(info.value)
    assert "no Python module" in message and "jason" in message
    assert "json" in message


def test_broken_module_is_wrapped_as_an_import_error():
    def loader(path):
        raise RuntimeError("circular import while loading")

    with pytest.raises(PyImportError, match="circular import while loading"):
        PyImportNamespace(loader=loader).bind(parse_import_line("pyimport bad"))


def test_module_not_found_from_loader_keeps_the_missing_name():
    def loader(path):
        raise ModuleNotFoundError("No module named 'nope'", name="nope")

    with pytest.raises(PyImportError) as info:
        PyImportNamespace(loader=loader).bind(parse_import_line("pyimport nope"))
    assert "nope" in str(info.value)


def test_namespace_behaves_like_a_mapping():
    namespace = PyImportNamespace()
    namespace.bind_all([
        parse_import_line("from py:math import pi"),
        parse_import_line("pyimport json"),
    ])

    values = dict(namespace)
    assert values["pi"] == math.pi and values["json"].__name__ == "json"
    assert len(namespace) == 2 and "pi" in namespace and "missing" not in namespace
    assert namespace.as_dict() == values
    assert [entry["name"] for entry in namespace.report()] == ["pi", "json"]
    assert "PyImportNamespace" in repr(namespace)


def test_repeated_imports_reuse_the_loaded_module():
    calls = []

    def loader(path):
        calls.append(path)
        module = ModuleType(path)
        module.sqrt = math.sqrt
        module.floor = math.floor
        return module

    namespace = PyImportNamespace(loader=loader)
    namespace.bind(parse_import_line("from py:math import sqrt"))
    namespace.bind(parse_import_line("from py:math import floor"))

    assert calls == ["math"], "a module is imported once"


# ----------------------------------------------------------------- execution
def test_whisper_program_uses_an_imported_name():
    source = "from py:math import sqrt\nfn main():\n    return sqrt(144.0)\n"
    assert execute_wh_with_imports(source) == 12.0


def test_whisper_program_can_use_aliases_and_dotted_imports():
    source = (
        "from py:os.path import join as join_paths\n"
        "pyimport json\n"
        "fn main():\n"
        "    return join_paths('a', 'b')\n"
    )
    assert execute_wh_with_imports(source) == os.path.join("a", "b")


def test_whisper_program_receives_loader_supplied_modules():
    fake = ModuleType("fake_math")
    fake.double = lambda value: value * 2

    def loader(path):
        assert path == "fake_math"
        return fake

    source = "from py:fake_math import double\nfn main():\n    return double(21)\n"
    assert execute_wh_with_imports(source, loader=loader) == 42


def test_whisper_program_with_missing_import_fails_loudly():
    source = "from py:nonexistent_pkg import thing\nfn main():\n    return 1\n"
    with pytest.raises(PyImportError, match="nonexistent_pkg"):
        execute_wh_with_imports(source)


def test_old_pyimport_syntax_still_works_next_to_the_new_one():
    source = "pyimport math\nfrom py:json import dumps\nfn main():\n    return dumps(3)\n"
    assert execute_wh_with_imports(source) == "3"


def test_request_and_binding_are_plain_value_objects():
    request = parse_import_line("from py:math import sqrt")
    assert request.kind == "from" and request.dotted is False
    binding = ImportBinding("sqrt", "math", "math.sqrt", "name", 1)
    assert binding.as_dict() == {"name": "sqrt", "module": "math", "target": "math.sqrt",
                                 "kind": "name", "line": 1}


if __name__ == "__main__":
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("WHISP-396 PASS")
    raise SystemExit(code)
