"""Swarm agent Whisper Lang (.wh) cheat-sheet & few-shot prompt pack (WHISP2-095-R2).

Production prompt-pack builder for LLM coding agents working in Whisper Lang v2.0.
Every runtime few-shot program and runnable cheat entry in this pack is executed
against the real Whisper VM in the test-suite, and the tensor/shader entries are
verified through the canonical parser, so the prompt content reflects syntax the
toolchain actually accepts.

Public API:
    build_system_prompt(**kwargs)  -> prompt string (budget-friendly)
    build_prompt_bundle(**kwargs)  -> prompt + selection/truncation metadata
    few_shot_messages(**kwargs)    -> OpenAI-style chat message list
    cheatsheet(topics=None, tags=None)
    examples(ids=None, tags=None, limit=None)
    validate_pack(), pack_to_dict(), export_json(), estimate_tokens()
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Sequence

PACK_VERSION = "2.0"
PACK_ID = "whisper-lang-swarm-agent-pack"

__all__ = [
    "PACK_VERSION",
    "PACK_ID",
    "CheatEntry",
    "FewShotExample",
    "PromptPackError",
    "PromptBudgetError",
    "CHEATSHEET",
    "FEW_SHOT",
    "SYSTEM_PREAMBLE",
    "estimate_tokens",
    "cheatsheet",
    "examples",
    "all_tags",
    "validate_pack",
    "render_cheatsheet",
    "render_examples",
    "render_example",
    "pack_to_dict",
    "export_json",
    "build_prompt_bundle",
    "build_system_prompt",
    "few_shot_messages",
]


class PromptPackError(ValueError):
    """Raised for invalid pack selections or malformed prompt-pack input."""


class PromptBudgetError(PromptPackError):
    """Raised when max_chars is too small to fit the requested prompt pack."""


@dataclass(frozen=True)
class CheatEntry:
    """One cheat-sheet entry. `verification` is runtime, parse, or shader."""

    key: str
    title: str
    syntax: str
    notes: str
    tags: tuple[str, ...]
    verification: str = "runtime"


@dataclass(frozen=True)
class FewShotExample:
    """One few-shot example; runtime examples carry exact expected_output."""

    id: str
    title: str
    request: str
    code: str
    expected_output: str
    tags: tuple[str, ...]
    verification: str = "runtime"


SYSTEM_PREAMBLE = (
    "You are an expert Whisper Lang (.wh) engineer working inside the Swarm.\n"
    "Write real, runnable .wh code: indentation blocks with `fn main():` as the entry point,\n"
    "`let`/`var` bindings, `fn` functions, `if`/`elif`/`else`, `for`/`while`, `match`,\n"
    "`Ok`/`Err`/`Some`/`none`, string interpolation like \"value={x}\", and `|>` pipelines.\n"
    "Avoid inline braces for control flow and never write `!` for negation; use `not`.\n"
    "Use `shader wgsl { ... }` blocks for GPU compute and `tensor<dtype, [shape]>` for tensor signatures.\n"
    "Prefer small, verifiable programs; print a clear result from main()."
)

CHEATSHEET: tuple[CheatEntry, ...] = (
    CheatEntry(
        key="hello_world",
        title="Hello world entry point",
        syntax='fn main():\n    print("hello whisper")\n',
        notes="`fn main():` is the entry point. Use 4-space indentation; braces are optional for control flow but avoid inline blocks.",
        tags=("basics", "hello", "syntax"),
    ),
    CheatEntry(
        key="variables",
        title="Bindings and basic types",
        syntax=(
            'fn main():\n'
            '    let name = "whisper"\n'
            '    var count = 0\n'
            '    count = count + 2\n'
            '    let ratio: float = 1.5\n'
            '    print("{name} count={count} ratio={ratio}")\n'
        ),
        notes="`let` is immutable by convention, `var` for mutation. Types are int, float, str, bool, list, dict; annotations are optional (`let ratio: float = 1.5`).",
        tags=("basics", "variables", "types"),
    ),
    CheatEntry(
        key="conditionals",
        title="if / elif / else",
        syntax=(
            'fn classify(n: int) -> str:\n'
            '    if n < 0:\n'
            '        return "neg"\n'
            '    elif n == 0:\n'
            '        return "zero"\n'
            '    else:\n'
            '        return "pos"\n'
            '\n'
            'fn main():\n'
            '    print(classify(-2) + "," + classify(0) + "," + classify(5))\n'
        ),
        notes="Indentation-only branches; `elif` chains and `not` for negation (the VM transpiler does not translate `!`).",
        tags=("basics", "control-flow", "conditionals"),
    ),
    CheatEntry(
        key="loops",
        title="while and for loops",
        syntax=(
            'fn main():\n'
            '    let xs = [2, 4, 6]\n'
            '    let total = 0\n'
            '    for x in xs:\n'
            '        total = total + x\n'
            '    let i = 0\n'
            '    while i < 3:\n'
            '        i = i + 1\n'
            '    print("total={total} i={i}")\n'
        ),
        notes="`for item in items:` iterates lists and `range(0, n)`; `while cond:` loops while truthy. Assigning inside a loop uses a `var` or reassignable `let` binding.",
        tags=("basics", "control-flow", "loops"),
    ),
    CheatEntry(
        key="functions",
        title="Functions, parameters, return values",
        syntax=(
            'fn add(a: int, b: int) -> int:\n'
            '    return a + b\n'
            '\n'
            'fn greet(who: str) -> str:\n'
            '    return "hi " + who\n'
            '\n'
            'fn main():\n'
            '    print(add(2, 3))\n'
            '    print(greet("swarm"))\n'
        ),
        notes="Declare with `fn name(arg: type) -> return_type:`; `return` exits early. Functions can call other functions defined in the same module.",
        tags=("basics", "functions", "types"),
    ),
    CheatEntry(
        key="structs",
        title="Struct declarations and literals",
        syntax=(
            'struct Point {\n'
            '    x: int,\n'
            '    y: int,\n'
            '}\n'
            '\n'
            'fn main():\n'
            '    let p = Point { x: 3, y: 4 }\n'
            '    print("x={p.x} y={p.y}")\n'
        ),
        notes="Struct literals use `Name { field: value }`; fields are read with `p.field` and can be printed inside string interpolation.",
        tags=("types", "structs", "data"),
    ),
    CheatEntry(
        key="lists",
        title="Lists and mutation",
        syntax=(
            'fn main():\n'
            '    let xs = [1, 2, 3]\n'
            '    xs.append(4)\n'
            '    let total = 0\n'
            '    for x in xs:\n'
            '        total = total + x\n'
            '    print("{len(xs)} items total={total}")\n'
        ),
        notes="List literals use `[...]`; `.append(x)`, `len(xs)`, and indexing `xs[0]` work. Dictionaries use `{ \"key\": value }` literals.",
        tags=("basics", "collections", "lists"),
    ),
    CheatEntry(
        key="strings",
        title="Strings and interpolation",
        syntax=(
            'fn main():\n'
            '    let who = "swarm"\n'
            '    let version = 2\n'
            '    let info = {"name": who, "version": version}\n'
            '    print("{info[\'name\']} v{info[\'version\']}")\n'
        ),
        notes='String interpolation supports expressions like "{count}" and "{d[\'key\']}". Concatenate with `+`; convert ints with `str(n)`.',
        tags=("basics", "strings"),
    ),
    CheatEntry(
        key="result_option",
        title="Ok / Err / Some / none",
        syntax=(
            'fn parse_flag(n: int) -> str:\n'
            '    let r = Ok(n * 2)\n'
            '    if r.is_ok():\n'
            '        return "ok=" + str(r.unwrap())\n'
            '    return "err"\n'
            '\n'
            'fn main():\n'
            '    print(parse_flag(21))\n'
            '    let e = Err("nope")\n'
            '    print(e.is_err())\n'
        ),
        notes="`Ok(v)`/`Err(msg)` carry `.is_ok()`, `.is_err()`, `.unwrap()`; `Some(v)`/`none` model optional values. Match on variants when branching.",
        tags=("basics", "errors", "result"),
    ),
    CheatEntry(
        key="pipelines",
        title="Pipeline operator |>",
        syntax=(
            'fn double(x: int) -> int:\n'
            '    return x * 2\n'
            '\n'
            'fn main():\n'
            '    let value = 21 |> double\n'
            '    print(value)\n'
        ),
        notes="`x |> f` passes `x` as the first argument of `f`; chain multiple stages left-to-right: `x |> f |> g`.",
        tags=("basics", "functions", "pipelines"),
    ),
    CheatEntry(
        key="match_cases",
        title="Pattern matching with match",
        syntax=(
            'fn label(n: int) -> str:\n'
            '    match n:\n'
            '        case 0:\n'
            '            return "zero"\n'
            '        case 1:\n'
            '            return "one"\n'
            '        case _:\n'
            '            return "many"\n'
            '\n'
            'fn main():\n'
            '    print(label(0) + "," + label(1) + "," + label(5))\n'
        ),
        notes="Use `match expr:` with indented `case value:` arms; `case _:` is the wildcard arm. Arm bodies return or assign like normal blocks.",
        tags=("control-flow", "match", "syntax"),
    ),
    CheatEntry(
        key="error_handling",
        title="Raising errors",
        syntax=(
            'fn check(n: int) -> int:\n'
            '    if n < 0:\n'
            '        raise ValueError("negative input")\n'
            '    return n\n'
            '\n'
            'fn main():\n'
            '    print(check(7))\n'
        ),
        notes="`raise ValueError(\"message\")` throws a real runtime error; callers can guard inputs or return `Err(...)` instead of raising.",
        tags=("errors", "basics", "exceptions"),
    ),
    CheatEntry(
        key="pyimport",
        title="Host Python interop",
        syntax=(
            'pyimport math as host_math\n'
            '\n'
            'fn main():\n'
            '    print(host_math.floor(3.7))\n'
        ),
        notes="`pyimport module as alias` imports a Python module for host interop; keep pure `.wh` code free of pyimport when portability matters.",
        tags=("interop", "python", "modules"),
    ),
    CheatEntry(
        key="tensor_types",
        title="Tensor types in signatures",
        syntax=(
            'fn add_tensors(a: tensor<f32, [2, 2]>, b: tensor<f32, [2, 2]>) -> tensor<f32, [2, 2]>:\n'
            '    return a + b\n'
        ),
        notes="Tensor signatures use `tensor<dtype, [shape]>` with dtypes like f32/f64 and literal or symbolic dims (`N`, `?`). Elementwise `+ - * /` and `@` lower through TensorIR.",
        tags=("ai-native", "tensor", "types"),
        verification="parse",
    ),
    CheatEntry(
        key="shader_blocks",
        title="WGSL shader blocks",
        syntax=(
            'shader wgsl {\n'
            '    @group(0) @binding(0) var<storage, read> inp: array<f32>;\n'
            '    @group(0) @binding(1) var<storage, read_write> outp: array<f32>;\n'
            '    @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n'
            '        let i = gid.x;\n'
            '        outp[i] = inp[i] * 2.0;\n'
            '    }\n'
            '}\n'
            '\n'
            'fn main():\n'
            '    print("wgsl embedded")\n'
        ),
        notes="Embed WGSL verbatim inside `shader wgsl { ... }` at module scope; the parser preserves the block source for GPU/WGSL codegen.",
        tags=("ai-native", "shader", "wgsl", "gpu"),
        verification="shader",
    ),
)

FEW_SHOT: tuple[FewShotExample, ...] = (
    FewShotExample(
        id="hello_world",
        title="Print a greeting",
        request="Write a Whisper .wh program that prints hello whisper.",
        code='fn main():\n    print("hello whisper")\n',
        expected_output="hello whisper",
        tags=("basics", "hello"),
    ),
    FewShotExample(
        id="loop_sum",
        title="Sum a list with a for loop",
        request="Sum the numbers [1, 2, 3, 4, 5] with a for loop and print the total as `total=<n>`.",
        code='fn main():\n    let nums = [1, 2, 3, 4, 5]\n    let total = 0\n    for n in nums:\n        total = total + n\n    print("total={total}")\n',
        expected_output="total=15",
        tags=("basics", "lists", "loops"),
    ),
    FewShotExample(
        id="struct_point",
        title="Struct construction and field access",
        request="Define a Point struct with int fields x and y, construct (3, 4), and print `x=3 y=4`.",
        code='struct Point {\n    x: int,\n    y: int,\n}\n\nfn main():\n    let p = Point { x: 3, y: 4 }\n    print("x={p.x} y={p.y}")\n',
        expected_output="x=3 y=4",
        tags=("types", "structs"),
    ),
    FewShotExample(
        id="result_half",
        title="Ok/Err result handling",
        request="Return Ok(n / 2) for even n and Err(\"odd\") otherwise; print the unwrapped value of 42 and whether 7 errored.",
        code='fn half_if_even(n: int) -> Result:\n    if n % 2 == 0:\n        return Ok(n / 2)\n    return Err("odd")\n\nfn main():\n    let good = half_if_even(42)\n    let bad = half_if_even(7)\n    if good.is_ok():\n        print("half={good.unwrap()}")\n    print("err={bad.is_err()}")\n',
        expected_output="half=21.0\nerr=True",
        tags=("basics", "errors", "result"),
    ),
    FewShotExample(
        id="match_label",
        title="Match arms for labels",
        request="Map 0 to zero, 1 to one, and any other int to many; print labels for 0, 1, 5 comma-separated.",
        code='fn label(n: int) -> str:\n    match n:\n        case 0:\n            return "zero"\n        case 1:\n            return "one"\n        case _:\n            return "many"\n\nfn main():\n    print(label(0) + "," + label(1) + "," + label(5))\n',
        expected_output="zero,one,many",
        tags=("basics", "control-flow", "match"),
    ),
    FewShotExample(
        id="pipeline_double",
        title="Pipeline double",
        request="Define double(x) returning x*2 and compute 21 via the pipeline operator, printing the result.",
        code='fn double(x: int) -> int:\n    return x * 2\n\nfn main():\n    let value = 21 |> double\n    print(value)\n',
        expected_output="42",
        tags=("basics", "functions", "pipelines"),
    ),
    FewShotExample(
        id="list_report",
        title="List append and summary",
        request="Start with [1,2,3], append 4, sum all items, and print `<len> items total=<sum>`.",
        code='fn main():\n    let xs = [1, 2, 3]\n    xs.append(4)\n    let total = 0\n    for x in xs:\n        total = total + x\n    print("{len(xs)} items total={total}")\n',
        expected_output="4 items total=10",
        tags=("basics", "lists", "strings"),
    ),
    FewShotExample(
        id="pyimport_math",
        title="Host Python interop",
        request="Import Python math as host_math and print floor(3.7).",
        code='pyimport math as host_math\n\nfn main():\n    print(host_math.floor(3.7))\n',
        expected_output="3",
        tags=("interop", "python", "modules"),
    ),
    FewShotExample(
        id="tensor_add_decl",
        title="Tensor add signature",
        request="Declare a function add_tensors that elementwise-adds two 2x2 f32 tensors and returns a 2x2 f32 tensor.",
        code="fn add_tensors(a: tensor<f32, [2, 2]>, b: tensor<f32, [2, 2]>) -> tensor<f32, [2, 2]>:\n    return a + b\n",
        expected_output="",
        tags=("ai-native", "tensor", "types"),
        verification="parse",
    ),
    FewShotExample(
        id="wgsl_scale",
        title="Embedded WGSL scale kernel",
        request="Embed a WGSL compute shader that multiplies storage buffer inp by 2.0 into outp with workgroup size 64.",
        code=(
            "shader wgsl {\n"
            "    @group(0) @binding(0) var<storage, read> inp: array<f32>;\n"
            "    @group(0) @binding(1) var<storage, read_write> outp: array<f32>;\n"
            "    @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
            "        let i = gid.x;\n"
            "        outp[i] = inp[i] * 2.0;\n"
            "    }\n"
            "}\n"
        ),
        expected_output="",
        tags=("ai-native", "shader", "wgsl", "gpu"),
        verification="shader",
    ),
)


def _as_tuple_filter(value: str | Iterable[str] | None, name: str) -> tuple[str, ...] | None:
    if value is None:
        return None
    if isinstance(value, str):
        items = (value,)
    else:
        try:
            items = tuple(value)
        except TypeError as exc:
            raise PromptPackError(
                f"{name} must be a string or iterable of non-empty strings"
            ) from exc
    for item in items:
        if not isinstance(item, str) or not item.strip():
            raise PromptPackError(f"{name} entries must be non-empty strings")
    return items


def all_tags() -> list[str]:
    """Sorted unique tags across the cheat sheet and few-shot examples."""
    tags: set[str] = set()
    for entry in CHEATSHEET:
        tags.update(entry.tags)
    for example in FEW_SHOT:
        tags.update(example.tags)
    return sorted(tags)


def cheatsheet(
    topics: str | Iterable[str] | None = None,
    tags: str | Iterable[str] | None = None,
) -> list[CheatEntry]:
    """Select cheat-sheet entries by key/tag (`topics`) and tag (`tags`)."""
    topic_filter = _as_tuple_filter(topics, "topics")
    tag_filter = _as_tuple_filter(tags, "tags")
    tag_set = set(tag_filter or ())
    valid_keys = {entry.key for entry in CHEATSHEET}
    valid_tags = set(all_tags())
    if topic_filter:
        for topic in topic_filter:
            if topic not in valid_keys and topic not in valid_tags:
                raise PromptPackError(
                    f"unknown topic {topic!r}; valid keys: {sorted(valid_keys)}"
                )
    if tag_filter:
        for tag in tag_filter:
            if tag not in valid_tags:
                raise PromptPackError(f"unknown tag {tag!r}; valid tags: {sorted(valid_tags)}")
    selected: list[CheatEntry] = []
    for entry in CHEATSHEET:
        if topic_filter and not (
            entry.key in topic_filter or any(t in topic_filter for t in entry.tags)
        ):
            continue
        if tag_set and not tag_set.intersection(entry.tags):
            continue
        selected.append(entry)
    return selected


def examples(
    ids: str | Iterable[str] | None = None,
    tags: str | Iterable[str] | None = None,
    limit: int | None = None,
    *,
    example_ids: str | Iterable[str] | None = None,
) -> list[FewShotExample]:
    """Select few-shot examples by id (order preserved) and/or tags.

    `example_ids` is accepted as an alias for `ids`; passing both raises.
    """
    if ids is not None and example_ids is not None:
        raise PromptPackError("pass either ids or example_ids, not both")
    id_filter = _as_tuple_filter(ids if ids is not None else example_ids, "ids")
    tag_filter = _as_tuple_filter(tags, "tags")
    by_id = {example.id: example for example in FEW_SHOT}
    if id_filter:
        for example_id in id_filter:
            if example_id not in by_id:
                raise PromptPackError(
                    f"unknown example id {example_id!r}; valid ids: {sorted(by_id)}"
                )
        selected = [by_id[example_id] for example_id in id_filter]
    else:
        selected = list(FEW_SHOT)
    if tag_filter:
        valid_tags = set(all_tags())
        for tag in tag_filter:
            if tag not in valid_tags:
                raise PromptPackError(f"unknown tag {tag!r}; valid tags: {sorted(valid_tags)}")
        tag_set = set(tag_filter)
        selected = [ex for ex in selected if tag_set.intersection(ex.tags)]
    if limit is not None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise PromptPackError("limit must be a positive integer")
        selected = selected[:limit]
    return selected


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 characters per token); 0 for empty text."""
    if not isinstance(text, str):
        raise PromptPackError("text must be a string")
    if not text:
        return 0
    return max(1, int(math.ceil(len(text) / 4.0)))


def _fence(language: str, body: str) -> str:
    return f"```{language}\n{body.rstrip()}\n```"


def render_cheatsheet(entries: Sequence[CheatEntry]) -> str:
    """Render cheat-sheet entries as markdown sections with balanced fences."""
    blocks = []
    for entry in entries:
        blocks.append(
            f"### {entry.key}: {entry.title}\n{_fence('whisper', entry.syntax)}\n{entry.notes}"
        )
    return "\n\n".join(blocks)


def render_example(example: FewShotExample) -> str:
    """Render one few-shot example in request / code / output form."""
    parts = [
        f"### Example {example.id}: {example.title}",
        f"**Request:** {example.request}",
        _fence("whisper", example.code),
    ]
    if example.verification == "runtime":
        parts.append(f"**Expected output:**\n{_fence('text', example.expected_output)}")
    else:
        parts.append(f"*(verified via {example.verification}; no runtime output)*")
    return "\n".join(parts)


def render_examples(items: Sequence[FewShotExample]) -> str:
    """Render few-shot examples as markdown sections."""
    return "\n\n".join(render_example(example) for example in items)


def validate_pack() -> dict[str, Any]:
    """Validate internal consistency of the built-in pack; return a report."""
    issues: list[str] = []
    keys: set[str] = set()
    for entry in CHEATSHEET:
        if not entry.key or not entry.title or not entry.syntax or not entry.notes:
            issues.append(f"incomplete cheat entry: {entry.key!r}")
        if entry.key in keys:
            issues.append(f"duplicate cheat key: {entry.key!r}")
        keys.add(entry.key)
        if not entry.tags:
            issues.append(f"cheat entry has no tags: {entry.key!r}")
        if entry.verification not in ("runtime", "parse", "shader"):
            issues.append(f"bad verification mode on {entry.key!r}: {entry.verification!r}")
        if "```" in entry.syntax:
            issues.append(f"cheat syntax contains a fence: {entry.key!r}")
    ids: set[str] = set()
    for example in FEW_SHOT:
        if not example.id or not example.title or not example.request or not example.code:
            issues.append(f"incomplete example: {example.id!r}")
        if example.id in ids:
            issues.append(f"duplicate example id: {example.id!r}")
        ids.add(example.id)
        if not example.tags:
            issues.append(f"example has no tags: {example.id!r}")
        if example.verification not in ("runtime", "parse", "shader"):
            issues.append(f"bad verification mode on {example.id!r}: {example.verification!r}")
        if example.verification == "runtime" and not example.expected_output:
            issues.append(f"runtime example missing expected_output: {example.id!r}")
        if example.verification != "runtime" and example.expected_output:
            issues.append(f"non-runtime example has expected_output: {example.id!r}")
        if "```" in example.code or "```" in example.expected_output:
            issues.append(f"example contains a fence: {example.id!r}")
    return {
        "ok": not issues,
        "issues": issues,
        "cheatsheet_count": len(CHEATSHEET),
        "example_count": len(FEW_SHOT),
        "tags": all_tags(),
    }


def pack_to_dict() -> dict[str, Any]:
    """Serializable representation of the entire pack."""
    return {
        "pack_id": PACK_ID,
        "version": PACK_VERSION,
        "preamble": SYSTEM_PREAMBLE,
        "cheatsheet": [
            {**asdict(entry), "tags": list(entry.tags)} for entry in CHEATSHEET
        ],
        "examples": [
            {**asdict(example), "tags": list(example.tags)} for example in FEW_SHOT
        ],
    }


def export_json(indent: int | None = 2) -> str:
    """Deterministic JSON export of the pack."""
    return json.dumps(pack_to_dict(), indent=indent, sort_keys=True)


def _resolve_blocks(
    *,
    topics: str | Iterable[str] | None,
    tags: str | Iterable[str] | None,
    example_ids: str | Iterable[str] | None,
    include_cheatsheet: bool,
    include_examples: bool,
) -> tuple[list[CheatEntry], list[FewShotExample]]:
    if not isinstance(include_cheatsheet, bool) or not isinstance(include_examples, bool):
        raise PromptPackError("include_cheatsheet and include_examples must be booleans")
    if not include_cheatsheet and not include_examples:
        raise PromptPackError("nothing to include: enable cheatsheet or examples")
    if not include_cheatsheet and topics is not None:
        raise PromptPackError("topics filter requires include_cheatsheet=True")
    if not include_examples and example_ids is not None:
        raise PromptPackError("example_ids requires include_examples=True")
    entries: list[CheatEntry] = []
    if include_cheatsheet:
        entries = cheatsheet(topics=topics, tags=tags)
        if not entries:
            raise PromptPackError("no cheatsheet entries match selection")
    selected_examples: list[FewShotExample] = []
    if include_examples:
        selected_examples = examples(ids=example_ids, tags=tags)
        if not selected_examples:
            raise PromptPackError("no examples match selection")
    return entries, selected_examples


def build_prompt_bundle(
    *,
    topics: str | Iterable[str] | None = None,
    tags: str | Iterable[str] | None = None,
    example_ids: str | Iterable[str] | None = None,
    include_cheatsheet: bool = True,
    include_examples: bool = True,
    max_chars: int | None = None,
    preamble: str | None = None,
) -> dict[str, Any]:
    """Build the prompt and return selection/budget metadata.

    With `max_chars`, whole markdown blocks (preamble, cheat entries, examples)
    are added in priority order until the next block would exceed the budget;
    fenced code blocks are never cut in half.
    """
    entries, selected_examples = _resolve_blocks(
        topics=topics,
        tags=tags,
        example_ids=example_ids,
        include_cheatsheet=include_cheatsheet,
        include_examples=include_examples,
    )
    if preamble is None:
        intro = SYSTEM_PREAMBLE
    else:
        if not isinstance(preamble, str) or not preamble.strip():
            raise PromptPackError("preamble must be a non-empty string or None")
        intro = preamble.strip()
    if max_chars is not None:
        if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 1:
            raise PromptPackError("max_chars must be a positive integer or None")
        if len(intro) > max_chars:
            raise PromptBudgetError(
                f"max_chars={max_chars} is too small for the preamble ({len(intro)} chars)"
            )

    blocks: list[tuple[str, str, Any]] = []
    if include_cheatsheet:
        blocks.append(("section", "## Whisper Lang Cheat Sheet", None))
        for entry in entries:
            blocks.append(("entry", render_cheatsheet([entry]), entry))
    if include_examples:
        blocks.append(("section", "## Few-Shot Examples", None))
        for example in selected_examples:
            blocks.append(("example", render_example(example), example))

    parts = [intro]
    included_keys: list[str] = []
    included_example_ids: list[str] = []
    truncated = False
    for kind, text, item in blocks:
        separator = "\n\n" if parts else ""
        candidate = "\n".join(parts) + separator + text
        if max_chars is not None and len(candidate) > max_chars:
            truncated = True
            break
        parts.append(text)
        if kind == "entry":
            included_keys.append(item.key)
        elif kind == "example":
            included_example_ids.append(item.id)
    prompt = "\n\n".join(parts)
    if max_chars is not None and len(prompt) > max_chars:  # pragma: no cover - defensive
        raise PromptBudgetError("internal budget accounting error")
    if max_chars is not None and truncated and not included_keys and not included_example_ids:
        raise PromptBudgetError(
            f"max_chars={max_chars} is too small to include any section; "
            f"preamble alone is {len(intro)} chars"
        )
    return {
        "prompt": prompt,
        "included_entry_keys": included_keys,
        "included_example_ids": included_example_ids,
        "truncated": truncated,
        "chars": len(prompt),
        "estimated_tokens": estimate_tokens(prompt),
    }


def build_system_prompt(
    *,
    topics: str | Iterable[str] | None = None,
    tags: str | Iterable[str] | None = None,
    example_ids: str | Iterable[str] | None = None,
    include_cheatsheet: bool = True,
    include_examples: bool = True,
    max_chars: int | None = None,
    preamble: str | None = None,
) -> str:
    """Return the assembled system prompt string (see build_prompt_bundle)."""
    return build_prompt_bundle(
        topics=topics,
        tags=tags,
        example_ids=example_ids,
        include_cheatsheet=include_cheatsheet,
        include_examples=include_examples,
        max_chars=max_chars,
        preamble=preamble,
    )["prompt"]


def few_shot_messages(
    *,
    topics: str | Iterable[str] | None = None,
    tags: str | Iterable[str] | None = None,
    example_ids: str | Iterable[str] | None = None,
    include_cheatsheet: bool = True,
    preamble: str | None = None,
) -> list[dict[str, str]]:
    """Return chat turns: system (preamble + cheatsheet) then user/assistant pairs."""
    entries, selected_examples = _resolve_blocks(
        topics=topics,
        tags=tags,
        example_ids=example_ids,
        include_cheatsheet=include_cheatsheet,
        include_examples=True,
    )
    if preamble is None:
        intro = SYSTEM_PREAMBLE
    else:
        if not isinstance(preamble, str) or not preamble.strip():
            raise PromptPackError("preamble must be a non-empty string or None")
        intro = preamble.strip()
    system_parts = [intro]
    if include_cheatsheet:
        system_parts.append("## Whisper Lang Cheat Sheet\n\n" + render_cheatsheet(entries))
    messages: list[dict[str, str]] = [{"role": "system", "content": "\n\n".join(system_parts)}]
    for example in selected_examples:
        messages.append({"role": "user", "content": example.request})
        messages.append({"role": "assistant", "content": _fence("whisper", example.code)})
    return messages
