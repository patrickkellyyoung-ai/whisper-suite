# Whisper Lang Language Specification v2.0

**Status:** executable-language reference for the v2.0 toolchain. This document
describes syntax and parser contracts implemented by the checked-in frontend.
It does not promote a design note, backend module, or roadmap item into a
language guarantee.

## 1. Scope and conformance

Whisper source files use UTF-8 and the `.wh` extension. The canonical syntax
entry point is `whisper_lang.frontend.unified_parser.parse_module`; the
indent-aware lexer is `whisper_lang.frontend.lexer.tokenize`. These components
accept more syntax than every execution target implements. A successful parse
does not promise that the subset interpreter, bytecode VM, native backend, or
WebAssembly backend can execute or compile every construct.

The examples below are parsed by the canonical frontend. Runtime support is
reported by the corresponding CLI or backend documentation and tests.

## 2. Source text, tokens, and comments

Source is decoded as UTF-8. Identifiers begin with a Unicode letter or `_` and
continue with letters, digits, or `_`. The current frontend keyword set is:

<!-- spec-keywords: and, as, break, continue, elif, else, enum, false, fn, for, from, if, import, in, let, match, mut, none, not, or, return, struct, true, while -->

`#` begins a line comment outside a string. Blank and comment-only lines do not
change indentation. The lexer emits `INDENT`, `DEDENT`, `NEWLINE`, and `EOF`
tokens for layout, along with exact source spans. Spans use one-based line and
column positions and zero-based, half-open Unicode code-point offsets. LSP
positions use UTF-16 code units.

Strings use single or double quotes and support escapes. Numeric tokens include
integer and decimal forms. Operators include arithmetic, comparisons, boolean
operators, assignment, calls, indexing, attribute access, `?`, `=>`, and the
pipeline operator where accepted by the parser.

## 3. Blocks and declarations

Blocks can use indentation with a colon or braces. Each block selects its own
style, so a module may contain either style. A function declaration has the
form:

```wh
pub fn add(left: i64, right: i64) -> i64:
    return left + right
```

`pub` marks a public function. `async fn` marks an asynchronous function.
Parameters may have optional type annotations; a return type follows `->`.
Function bodies contain statements and nested blocks.

Structures, schemas, and enumerations use named fields or variants:

```wh
struct Point:
    x: f64
    y: f64

enum Outcome:
    Empty
    Value(i64)
```

The parser also recognizes `trait`-related syntax in dedicated frontend
components. The canonical module parser currently builds structure nodes for
`struct`/`type`, `schema`, and `enum` declarations.

## 4. Types and expressions

Annotations accept named types, optional types (`T?`), indexed type forms,
`stream<T>`, and tensor types parsed by the tensor syntax component. Type
parsing is contextual: a type accepted by one compiler component may not yet
be supported by every backend.

Expressions use precedence-based parsing. The precedence groups, from low to
high, are `or`, `and`, comparisons, addition/subtraction,
multiplication/division/remainder/matrix multiplication, and exponentiation.
Unary operators, calls, attributes, indexing, list literals, optional
propagation, and `await` are parsed where applicable.

```wh
fn score(values: Values) -> i64:
    let first = values[0]
    if first > 0 and first < 100:
        return first * 2 + 1
    else:
        return 0
```

## 5. Statements and control flow

The canonical parser recognizes `let` and `var` bindings, `return`, `if` / 
`elif` / `else`, `while`, `for`, `break`, `continue`, assignments, expression
statements, and `match` expressions. `for await` is accepted only inside an
async function. Assignment operators include `=`, `+=`, `-=`, `*=`, and `/=`.

Patterns include wildcard, literal, binding, and enum-variant forms. Exhaustive
match checking is a semantic-analysis responsibility; parsing alone does not
prove exhaustiveness.

## 6. Modules and imports

The parser recognizes `import module`, `import module as alias`,
`from module import name, other`, and `pyimport` declarations. Import
resolution and Python-interoperability policy are runtime/package-manager
concerns. The standalone CLI and native backends may apply different policies.

## 7. AI-native syntax

An `agent` declaration contains a nonempty persona and may list tool names and
a memory binding. Indentation and brace forms are accepted by the agent syntax
parser:

```wh
agent Helper:
    persona: "Explain {topic:str} clearly."
    tools: [fs.read, search]
    memory: session
```

Prompt literals use the `prompt` prefix followed by a quoted template. Typed
slots use `{name:str}`, `{count:int}`, `{ratio:float}`, `{ready:bool}`, or
`{value:json}`. Slot type checking and rendering are provided by the prompt
literal component; the parser alone treats a prompt as syntax, not as an
external model call.

## 8. Embedded shader syntax

`shader wgsl { ... }` embeds a WGSL block. The WGSL scanner balances nested
braces while ignoring braces inside line and block comments. The embedded body
is kept verbatim and is not parsed as Whisper statements. An unterminated block
or block comment is a lexical error.

```wh
shader wgsl {
    @compute @workgroup_size(1)
    fn main() {
        let index = 0u;
    }
}
```

## 9. Lexer, parser, and diagnostics APIs

`tokenize(source)` returns frontend tokens and source spans. `parse_module`
returns a canonical module AST and raises `ParseError` for invalid syntax.
`parse_module_recovering` can preserve valid items around recoverable AI or
shader-tail errors. Semantic checks are performed by the `sema` pipeline, not
by the lexer. Diagnostic wording and stable codes are covered by compiler
tests; consumers should not infer validity from error-message text.

## 10. Toolchain surfaces and limits

The supported command surface is exposed by `python -m whisper_lang.cli.main
--help`. `run`, `check`, `build`, `test`, `fmt`, and LSP commands each have
their own documented execution contract. In particular, the standalone flat
statement interpreter is intentionally narrower than the canonical parser.
Native/LLVM, WASM, AI, tensor, and package modules are separate capabilities;
their presence does not establish that every source program has an end-to-end
path through every target.

This specification changes only when the executable frontend and its
regression tests establish a new stable contract. Historical copies are
`SPEC.md` and `SPEC_V1.md`; use this v2.0 document for the current canonical
parser behavior.
