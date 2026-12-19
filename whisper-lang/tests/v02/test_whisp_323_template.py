import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from whisper_lang.stdlib.template_lib import Template, TemplateError, render


def test_escaped_variables_and_explicit_plain_generation():
    template = Template('<p title="{{ user.name }}">{{ body }}</p>')
    data = {"user": {"name": 'A "quoted" & <user>'}, "body": "<script>alert('x')</script>"}
    assert template.render(data) == (
        '<p title="A &quot;quoted&quot; &amp; &lt;user&gt;">'
        "&lt;script&gt;alert(&#x27;x&#x27;)&lt;/script&gt;</p>"
    )
    assert render("{{ value }}", {"value": "<raw>"}, autoescape=False) == "<raw>"
    assert render("{{ value }}", {"value": None}) == ""
    assert render("{{ value }}", {"value": "{{ not_reparsed }}"}) == "{{ not_reparsed }}"


def test_nested_conditions_loops_metadata_and_scope_preservation():
    source = ("{% if enabled %}{% for user in users %}"
              "{{ loop.index }}:{% if user.active %}{{ user.name }}{% else %}inactive{% endif %}"
              "{% if not loop.last %},{% endif %}{% endfor %}{% else %}disabled{% endif %}"
              "|{{ user }}")
    template = Template(source)
    data = {"enabled": True, "users": [{"name": "Ada", "active": True},
                                      {"name": "Bob", "active": False}], "user": "outside"}
    assert template.render(data) == "1:Ada,2:inactive|outside"
    assert data["user"] == "outside"
    assert template.render({**data, "enabled": False}) == "disabled|outside"
    assert template.render({**data, "users": []}) == "|outside"


def test_nested_loop_variable_restoration_and_reusable_compilation():
    template = Template("{% for item in groups %}[{% for item in item %}{{ item }}{% endfor %}]"
                        "{% endfor %}{{ item }}")
    assert template.render({"groups": [["a", "b"], ["c"]], "item": "outer"}) == "[ab][c]outer"
    assert template.render({"groups": [["changed"]], "item": "end"}) == "[changed]end"


@pytest.mark.parametrize("source", [
    "{{ value", "{% if flag %}unclosed", "{% for x in items %}unclosed",
    "{% else %}", "{% if x %}{% endfor %}", "{{ user.__class__ }}",
    "{{ function() }}", "{% import os %}", "{% for loop in data %}{% endfor %}",
])
def test_invalid_or_executable_template_syntax_is_rejected(source):
    with pytest.raises(TemplateError):
        Template(source)


def test_missing_values_nondata_context_and_expansion_limits_are_explicit():
    with pytest.raises(TemplateError, match="Missing"):
        render("{{ missing }}", {})
    with pytest.raises(TemplateError, match="only data"):
        render("{{ value }}", {"value": object()})
    with pytest.raises(TemplateError, match="max_output"):
        render("{{ value }}", {"value": "<" * 100}, max_output=200)
    with pytest.raises(TemplateError, match="max_iterations"):
        render("{% for x in items %}{% for y in items %}{{ x }}{% endfor %}{% endfor %}",
               {"items": [1, 2, 3]}, max_iterations=5)
    with pytest.raises(TemplateError, match="require a list"):
        render("{% for x in items %}{{ x }}{% endfor %}", {"items": "not a list"})
    with pytest.raises(TemplateError, match="size or nesting"):
        data = []
        data.append(data)
        render("ok", {"cycle": data})
    print("nested templates reject missing data and bounded expansion failures explicitly")


def test_real_whisper_program_renders_html_from_python_data():
    from whisper_lang.runtime.pyimport import execute_wh_with_pyimport

    source = """
pyimport whisper_lang.stdlib.template_lib as templates
fn main():
    let data = {"items": ["<one>", "two"]}
    return templates.render("{% for item in items %}<b>{{ item }}</b>{% endfor %}", data)
"""
    assert execute_wh_with_pyimport(source) == "<b>&lt;one&gt;</b><b>two</b>"
