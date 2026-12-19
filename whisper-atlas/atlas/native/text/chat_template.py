"""Safe sandboxed Jinja2-subset chat template renderer (Whisper ATLAS v3 native).

Supported syntax:
  {{ expr }}                      output an expression (filters: | trim | upper | lower | length | string)
  {% for x in seq %}...{% endfor %}   loop variables: loop.index0, loop.index, loop.first, loop.last
  {% if expr %}...{% elif expr %}...{% else %}...{% endif %}
  {# comment #}
  Expressions: names, dotted lookup (a.b, a['b']), string/int/float/bool/none literals,
  ==, !=, <, >, <=, >=, +, not, and, or, 'x' in y, parentheses.

Sandbox rules: attribute names starting with "_" are refused, there are no callables
in the environment, loops and output are capped, and unknown names render as empty.
"""

import re

MAX_OUTPUT_CHARS = 1_000_000
MAX_LOOP_ITERATIONS = 10_000
MAX_TEMPLATE_CHARS = 200_000


class TemplateError(Exception):
    """Raised for malformed templates or sandbox violations."""


_TOKEN_RE = re.compile(r"\{\{(.*?)\}\}|\{%(.*?)%\}|\{#.*?#\}", re.DOTALL)
_EXPR_TOKEN_RE = re.compile(
    r"\s*(?:(?P<num>\d+\.\d+|\d+)|(?P<str>'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\")"
    r"|(?P<op>==|!=|<=|>=|[<>+()\[\].|,])|(?P<name>[A-Za-z_][A-Za-z0-9_]*))"
)
_WORDS = {"and", "or", "not", "in", "true", "True", "false", "False", "none", "None"}
_FILTERS = {
    "trim": lambda v: str(v).strip(),
    "upper": lambda v: str(v).upper(),
    "lower": lambda v: str(v).lower(),
    "length": lambda v: len(v),
    "string": lambda v: str(v),
}


def _tokenize_expr(src):
    tokens, pos = [], 0
    src = src.rstrip()
    while pos < len(src):
        m = _EXPR_TOKEN_RE.match(src, pos)
        if not m or m.end() == pos:
            if src[pos:].strip() == "":
                break
            raise TemplateError(f"bad expression near: {src[pos:pos+20]!r}")
        pos = m.end()
        if m.group("num") is not None:
            text = m.group("num")
            tokens.append(("num", float(text) if "." in text else int(text)))
        elif m.group("str") is not None:
            raw = m.group("str")[1:-1]
            tokens.append(("str", re.sub(r"\\(.)", r"\1", raw)))
        elif m.group("op") is not None:
            tokens.append(("op", m.group("op")))
        else:
            tokens.append(("name", m.group("name")))
    return tokens


class _ExprParser:
    def __init__(self, tokens):
        self.toks = tokens
        self.i = 0

    def peek(self):
        return self.toks[self.i] if self.i < len(self.toks) else (None, None)

    def take(self):
        tok = self.peek()
        self.i += 1
        return tok

    def expect_op(self, value):
        kind, val = self.take()
        if kind != "op" or val != value:
            raise TemplateError(f"expected {value!r}")

    def parse(self):
        node = self.p_or()
        if self.i != len(self.toks):
            raise TemplateError("unexpected trailing tokens in expression")
        return node

    def p_or(self):
        node = self.p_and()
        while self.peek() == ("name", "or"):
            self.take()
            node = ("or", node, self.p_and())
        return node

    def p_and(self):
        node = self.p_not()
        while self.peek() == ("name", "and"):
            self.take()
            node = ("and", node, self.p_not())
        return node

    def p_not(self):
        if self.peek() == ("name", "not"):
            self.take()
            return ("not", self.p_not())
        return self.p_compare()

    def p_compare(self):
        node = self.p_add()
        kind, val = self.peek()
        if kind == "op" and val in ("==", "!=", "<", ">", "<=", ">="):
            self.take()
            return ("cmp", val, node, self.p_add())
        if (kind, val) == ("name", "in"):
            self.take()
            return ("in", node, self.p_add())
        return node

    def p_add(self):
        node = self.p_postfix()
        while self.peek() == ("op", "+"):
            self.take()
            node = ("add", node, self.p_postfix())
        return node

    def p_postfix(self):
        node = self.p_atom()
        while True:
            kind, val = self.peek()
            if (kind, val) == ("op", "."):
                self.take()
                k2, name = self.take()
                if k2 != "name":
                    raise TemplateError("attribute name expected after '.'")
                node = ("attr", node, name)
            elif (kind, val) == ("op", "["):
                self.take()
                key = self.p_or()
                self.expect_op("]")
                node = ("item", node, key)
            elif (kind, val) == ("op", "|"):
                self.take()
                k2, fname = self.take()
                if k2 != "name" or fname not in _FILTERS:
                    raise TemplateError(f"unknown filter {fname!r}")
                node = ("filter", fname, node)
            else:
                return node

    def p_atom(self):
        kind, val = self.take()
        if kind in ("num", "str"):
            return ("lit", val)
        if kind == "name":
            if val in ("true", "True"):
                return ("lit", True)
            if val in ("false", "False"):
                return ("lit", False)
            if val in ("none", "None"):
                return ("lit", None)
            if val in _WORDS:
                raise TemplateError(f"unexpected keyword {val!r}")
            return ("name", val)
        if (kind, val) == ("op", "("):
            node = self.p_or()
            self.expect_op(")")
            return node
        raise TemplateError(f"unexpected token {val!r}")


def _lookup_attr(obj, name):
    if name.startswith("_"):
        raise TemplateError(f"sandbox: access to {name!r} is forbidden")
    if isinstance(obj, dict):
        return obj.get(name)
    return None


def _eval(node, ctx):
    kind = node[0]
    if kind == "lit":
        return node[1]
    if kind == "name":
        return ctx.get(node[1])
    if kind == "attr":
        return _lookup_attr(_eval(node[1], ctx), node[2])
    if kind == "item":
        obj, key = _eval(node[1], ctx), _eval(node[2], ctx)
        if isinstance(key, str) and key.startswith("_"):
            raise TemplateError("sandbox: access to underscore key is forbidden")
        if isinstance(obj, dict):
            return obj.get(key)
        if isinstance(obj, (list, tuple, str)) and isinstance(key, int):
            return obj[key] if -len(obj) <= key < len(obj) else None
        return None
    if kind == "filter":
        return _FILTERS[node[1]](_eval(node[2], ctx))
    if kind == "not":
        return not _eval(node[1], ctx)
    if kind == "and":
        return _eval(node[1], ctx) and _eval(node[2], ctx)
    if kind == "or":
        return _eval(node[1], ctx) or _eval(node[2], ctx)
    if kind == "in":
        return _eval(node[1], ctx) in (_eval(node[2], ctx) or ())
    if kind == "add":
        a, b = _eval(node[1], ctx), _eval(node[2], ctx)
        if a is None:
            a = ""
        if b is None:
            b = ""
        return a + b
    if kind == "cmp":
        a, b = _eval(node[2], ctx), _eval(node[3], ctx)
        op = node[1]
        try:
            return {
                "==": a == b, "!=": a != b, "<": a < b,
                ">": a > b, "<=": a <= b, ">=": a >= b,
            }[op]
        except TypeError:
            return False
    raise TemplateError(f"internal: unknown node {kind}")


def _parse_expr(src):
    return _ExprParser(_tokenize_expr(src)).parse()


def _parse_template(source):
    """Turn source into a nested tree: ('text', s) | ('out', expr) | ('for', var, seq, body)
    | ('if', [(cond_or_None, body), ...])."""
    if len(source) > MAX_TEMPLATE_CHARS:
        raise TemplateError("template too large")
    tokens = []
    pos = 0
    for m in _TOKEN_RE.finditer(source):
        if m.start() > pos:
            tokens.append(("text", source[pos:m.start()]))
        if m.group(1) is not None:
            tokens.append(("expr", m.group(1).strip()))
        elif m.group(2) is not None:
            tokens.append(("tag", m.group(2).strip()))
        pos = m.end()
    if pos < len(source):
        tokens.append(("text", source[pos:]))

    idx = [0]

    def parse_block(terminators):
        body = []
        while idx[0] < len(tokens):
            kind, val = tokens[idx[0]]
            if kind == "text":
                body.append(("text", val))
                idx[0] += 1
            elif kind == "expr":
                body.append(("out", _parse_expr(val)))
                idx[0] += 1
            else:
                word = val.split()[0] if val.split() else ""
                if word in terminators:
                    return body, word
                idx[0] += 1
                if word == "for":
                    m = re.fullmatch(r"for\s+([A-Za-z_][A-Za-z0-9_]*)\s+in\s+(.+)", val)
                    if not m:
                        raise TemplateError(f"bad for tag: {val!r}")
                    inner, _ = parse_block({"endfor"})
                    if idx[0] >= len(tokens):
                        raise TemplateError("missing endfor")
                    idx[0] += 1
                    body.append(("for", m.group(1), _parse_expr(m.group(2)), inner))
                elif word == "if":
                    branches = []
                    cond = _parse_expr(val[2:].strip())
                    inner, end = parse_block({"elif", "else", "endif"})
                    branches.append((cond, inner))
                    while end != "endif":
                        if idx[0] >= len(tokens):
                            raise TemplateError("missing endif")
                        _, tagval = tokens[idx[0]]
                        idx[0] += 1
                        if end == "elif":
                            cond = _parse_expr(tagval[4:].strip())
                        else:
                            cond = None
                        inner, end = parse_block({"elif", "else", "endif"})
                        branches.append((cond, inner))
                    idx[0] += 1  # consume endif
                    body.append(("if", branches))
                else:
                    raise TemplateError(f"unexpected tag: {word!r}")
        if terminators:
            raise TemplateError(f"missing {sorted(terminators)[0]}")
        return body, None

    tree, _ = parse_block(set())
    return tree


class _Renderer:
    def __init__(self):
        self.out = []
        self.size = 0

    def emit(self, text):
        self.size += len(text)
        if self.size > MAX_OUTPUT_CHARS:
            raise TemplateError("output limit exceeded")
        self.out.append(text)

    def run(self, nodes, ctx):
        for node in nodes:
            kind = node[0]
            if kind == "text":
                self.emit(node[1])
            elif kind == "out":
                v = _eval(node[1], ctx)
                self.emit("" if v is None else str(v))
            elif kind == "if":
                for cond, body in node[1]:
                    if cond is None or _eval(cond, ctx):
                        self.run(body, ctx)
                        break
            elif kind == "for":
                seq = _eval(node[2], ctx) or []
                if isinstance(seq, dict) or isinstance(seq, str):
                    raise TemplateError("for loops iterate over lists only")
                seq = list(seq)
                if len(seq) > MAX_LOOP_ITERATIONS:
                    raise TemplateError("loop iteration limit exceeded")
                for i, item in enumerate(seq):
                    inner = dict(ctx)
                    inner[node[1]] = item
                    inner["loop"] = {
                        "index0": i, "index": i + 1,
                        "first": i == 0, "last": i == len(seq) - 1,
                    }
                    self.run(node[3], inner)


def render_chat_template(source, messages, **extra):
    """Render a chat template string with messages and extra context variables.

    Returns the rendered string. Raises TemplateError on malformed input or sandbox violations.
    """
    tree = _parse_template(source)
    ctx = {"messages": list(messages or []), "add_generation_prompt": False}
    ctx.update(extra)
    r = _Renderer()
    r.run(tree, ctx)
    return "".join(r.out)


def main():
    demo = (
        "{% for m in messages %}<|{{ m.role }}|>{{ m.content | trim }}\n"
        "{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}"
    )
    out = render_chat_template(
        demo,
        [{"role": "user", "content": " hi "}],
        add_generation_prompt=True,
    )
    assert out == "<|user|>hi\n<|assistant|>", out
    print("CHAT_TEMPLATE_RENDERER_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
