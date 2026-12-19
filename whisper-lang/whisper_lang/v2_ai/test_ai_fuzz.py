"""Seeded generative parser regressions for 1,200 Whisper AI snippets."""
from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from whisper_lang.frontend.lexer import LexerError
from whisper_lang.frontend.unified_parser import AgentDecl, Binary, ParseError, ShaderBlock, parse_module

_CASES = 200
_SEEDS = (31687, 62401)


@pytest.mark.parametrize("seed", _SEEDS)
def test_random_tensor_annotations_roundtrip_and_report_bad_dimensions(seed):
    rng = random.Random(seed)
    for index in range(_CASES):
        rank = rng.randrange(7)
        dims = [rng.choice([str(rng.randrange(1024)), f"D{slot}", "?"]) for slot in range(rank)]
        element = rng.choice(["f32", "f64", "i32"])
        gap = rng.choice(["", " ", "\t"])
        if index % 5 == 0:
            bad = rng.choice(["-2", "1.5", "+3", "@"])
            declaration = f"tensor<{element},[{bad},{', '.join(dims)}]>"
            source = f"fn t_{index}(x: {declaration}) {{ return x }}"
            with pytest.raises(ParseError, match="nonnegative integer") as error:
                parse_module(source)
            assert error.value.span.start == source.index(bad)
        else:
            declaration = f"tensor<{gap}{element},{gap}[{(',' + gap).join(dims)}]{gap}>"
            source = f"fn t_{index}(x: {declaration}, y: {declaration}) {{ return x @ y + x }}"
            (fn,) = parse_module(source).items
            expected = f"tensor<{element}, [{', '.join(dims)}]>"
            assert [param.type for param in fn.params] == [expected, expected], source
            expression = fn.body.body[0].value
            assert isinstance(expression, Binary) and expression.op == "+" and expression.left.op == "@", source


@pytest.mark.parametrize("seed", _SEEDS)
def test_random_embedded_wgsl_retains_bytes_and_following_position(seed):
    rng = random.Random(seed)
    for index in range(_CASES):
        depth = rng.randrange(1, 7)
        eol = rng.choice(["\n", "\r\n"])
        comments = rng.choice(["/* { /* } */ } */", "// { ' unmatched quotes", "/* } */ // }"])
        body = eol.join([
            "", f"\t// shader {index}", f"\t{comments}",
            f"\t@compute @workgroup_size({rng.choice([1, 2, 4, 8])}) fn main() " + "{" * depth + "}" * depth,
            "",
        ])
        header = "shader" + rng.choice([" ", "\t", "  "]) + "wgsl {"
        if index % 5 == 0:
            broken = rng.choice(["/* unclosed }", "{"])
            with pytest.raises(LexerError, match=r"Unterminated.*(WGSL|comment)") as error:
                parse_module(header + body + broken + "}")
            assert (error.value.line, error.value.col) == (1, 1)
        else:
            shader = header + body + "}"
            code = shader + eol + "fn sentinel() { return 1 }"
            block, sentinel = parse_module(code).items
            assert isinstance(block, ShaderBlock) and block.code == body, code
            assert code[block.span.start:block.span.end] == shader
            assert sentinel.span.line == shader.count("\n") + 2 and sentinel.name == "sentinel"


@pytest.mark.parametrize("seed", _SEEDS)
def test_random_agent_fields_preserve_order_and_reject_duplicates(seed):
    rng = random.Random(seed)
    for index in range(_CASES):
        names = rng.sample(["read", "find", "catalog.get", "catalog.find", "summarize", "format"], rng.randrange(1, 7))
        memory = rng.choice(["none", "Session", "Scratch"])
        fields = [f'tools: [{", ".join(names)}]', f"memory: {memory}", f'persona: "Help with sample {index}"']
        rng.shuffle(fields)
        malformed = index % 5 == 0
        if malformed:
            fields.append(rng.choice(fields))
        if rng.choice([True, False]):
            code = f"agent Example{index} {{ " + "; ".join(fields) + " }\n"
        else:
            code = f"agent Example{index}:\n    " + "\n    ".join(fields) + "\n"
        code += "fn sentinel() { return 1 }"
        if malformed:
            with pytest.raises(ParseError, match="Duplicate agent section") as error:
                parse_module(code)
            assert error.value.span.start == code.rfind(fields[-1])
        else:
            agent, sentinel = parse_module(code).items
            assert isinstance(agent, AgentDecl) and agent.spec.name == f"Example{index}", code
            assert agent.spec.tools == tuple(names) and agent.spec.memory == (None if memory == "none" else memory)
            assert agent.spec.persona == f"Help with sample {index}" and sentinel.name == "sentinel"


def main() -> int:
    result = pytest.main([str(Path(__file__).resolve()), "-q", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("WHISP2-036-R2 1200 AI PARSER CASES PASSED")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
