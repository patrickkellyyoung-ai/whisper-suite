import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from atlas.native.text.chat_template import (  # noqa: E402
    MAX_LOOP_ITERATIONS,
    TemplateError,
    render_chat_template,
)

CHATML = (
    "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n"
    "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


class ChatTemplateRenderTests(unittest.TestCase):
    def test_chatml_full_conversation_with_generation_prompt(self):
        msgs = [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "hi"},
        ]
        out = render_chat_template(CHATML, msgs, add_generation_prompt=True)
        expected = (
            "<|im_start|>system\nbe brief<|im_end|>\n"
            "<|im_start|>user\nhi<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        self.assertEqual(out, expected)

    def test_generation_prompt_absent_when_false(self):
        out = render_chat_template(CHATML, [{"role": "user", "content": "x"}])
        self.assertNotIn("assistant", out)
        self.assertTrue(out.endswith("<|im_end|>\n"))

    def test_empty_message_list_renders_only_static_text(self):
        out = render_chat_template(CHATML, [], add_generation_prompt=True)
        self.assertEqual(out, "<|im_start|>assistant\n")

    def test_loop_variables_first_last_index(self):
        tpl = "{% for x in items %}{{ loop.index0 }}{% if loop.first %}F{% endif %}{% if loop.last %}L{% endif %};{% endfor %}"
        out = render_chat_template(tpl, [], items=["a", "b", "c"])
        self.assertEqual(out, "0F;1;2L;")

    def test_if_elif_else_chain(self):
        tpl = "{% if n == 1 %}one{% elif n == 2 %}two{% else %}many{% endif %}"
        self.assertEqual(render_chat_template(tpl, [], n=1), "one")
        self.assertEqual(render_chat_template(tpl, [], n=2), "two")
        self.assertEqual(render_chat_template(tpl, [], n=9), "many")

    def test_filters_trim_upper_lower_length(self):
        tpl = "{{ s | trim }}|{{ s | upper }}|{{ s | lower }}|{{ s | length }}"
        self.assertEqual(render_chat_template(tpl, [], s="  Ab  "), "Ab|  AB  |  ab  |6")

    def test_string_concat_and_in_operator(self):
        tpl = "{{ '<|' + role + '|>' }}{% if 'sys' in roles %}Y{% endif %}"
        out = render_chat_template(tpl, [], role="user", roles=["sys", "user"])
        self.assertEqual(out, "<|user|>Y")

    def test_boolean_and_not_operators(self):
        tpl = "{% if a and not b %}yes{% else %}no{% endif %}"
        self.assertEqual(render_chat_template(tpl, [], a=True, b=False), "yes")
        self.assertEqual(render_chat_template(tpl, [], a=True, b=True), "no")

    def test_missing_variable_renders_empty(self):
        self.assertEqual(render_chat_template("[{{ nope }}]", []), "[]")

    def test_comments_are_removed(self):
        self.assertEqual(render_chat_template("a{# secret #}b", []), "ab")

    def test_bracket_item_access_and_dotted_access(self):
        tpl = "{{ cfg['name'] }}-{{ cfg.level }}"
        self.assertEqual(render_chat_template(tpl, [], cfg={"name": "x", "level": 3}), "x-3")


class ChatTemplateSandboxTests(unittest.TestCase):
    def test_dunder_attribute_access_is_refused(self):
        with self.assertRaises(TemplateError):
            render_chat_template("{{ obj.__class__ }}", [], obj={})

    def test_underscore_item_key_is_refused(self):
        with self.assertRaises(TemplateError):
            render_chat_template("{{ d['_private'] }}", [], d={"_private": 1})

    def test_unknown_filter_is_rejected(self):
        with self.assertRaises(TemplateError):
            render_chat_template("{{ s | eval }}", [], s="x")

    def test_unclosed_for_block_is_rejected(self):
        with self.assertRaises(TemplateError):
            render_chat_template("{% for x in xs %}oops", [], xs=[1])

    def test_unclosed_if_block_is_rejected(self):
        with self.assertRaises(TemplateError):
            render_chat_template("{% if a %}oops", [], a=True)

    def test_loop_iteration_cap(self):
        xs = list(range(MAX_LOOP_ITERATIONS + 1))
        with self.assertRaises(TemplateError):
            render_chat_template("{% for x in xs %}{% endfor %}", [], xs=xs)

    def test_output_cap(self):
        with self.assertRaises(TemplateError):
            render_chat_template("{{ s }}", [], s="x" * 1_000_001)


def main():
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("ATLAS3-086-R2 PASS")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
