# The Whisper Cookbook — Beginner to Pro

A hands-on guide for people who have never programmed (and for experts
who want the fast path). Every Whisper code block in this cookbook is
executed by the doc-test verifier (`tests/v10/test_whisp_702_doc_tests.py`),
so what you read here is what actually runs.

## 1. Getting set up (5 minutes)

Whisper is a standalone toolchain — no IDE required.

1. Install Python 3.10 or newer.
2. Run the one-click installer for your platform, or from a source
   checkout run `python scripts/install_whisper_v1.py --install`.
3. Open a **new** terminal and confirm:

```powershell
whisper --version
```

4. Check your whole setup any time with:

```powershell
whisper doctor --py
```

That last command reports your Python, your detected project
environment (`.venv`, conda, uv), and whether the Python modules
your programs import are installed — with the exact fix command for
anything missing.

## 2. Your first program

Create a file `hello.wh` containing:

```whisper
print("Hello, Cookbook!")
```

Run it:

```powershell
whisper run hello.wh
```

Output:

```text
Hello, Cookbook!
```

`print(...)` writes a line of output. Quotes put text in a string;
anything inside quotes is shown exactly as written.

## 3. Variables: remembering things

`let` creates a name for a value. Once `let`, the name always refers
to that value; prefix with `var` when you intend to change it later.

```whisper
let name = "Ada"
let age = 36
print("Hello, " + name)
print(age + 6)
```

Output:

```text
Hello, Ada
42
```

The `+` between two texts joins them; between two numbers it adds.

## 4. Numbers

```whisper
let total = 19 + 23
print(total)
print(total / 2)
print(total % 5)
```

Output:

```text
42
21.0
2
```

`/ ` always produces a decimal (`21.0`). `%` is the remainder after
division (`42 % 5` is `2`).

For money-grade decimal arithmetic, Whisper literals support a `d`
suffix (for example `1.10d`); see `docs/STDLIB_V2.md`.

## 5. Joining text

```whisper
let first = "Whisper"
let second = "Cookbook"
print(first + " " + second)
```

Output:

```text
Whisper Cookbook
```

## 6. Making decisions

Curly braces group statements that run together:

```whisper
let x = 7
if x > 5 {
    print("Greater than 5")
} else {
    print("5 or less")
}
```

Output:

```text
Greater than 5
```

Comparisons (`>`, `<`, `==`, `!=`, `<=`, `>=`) produce `true`/`false`.
Boolean logic combines them with `and` / `or` / `not`:

```whisper
let a = true and false
let b = true or false
print(a)
print(b)
```

Output:

```text
False
True
```

## 7. Loops: doing things many times

`for i in 0..5` runs the block for `i` = 0, 1, 2, 3, 4:

```whisper
for i in 0..5 {
    print(i * i)
}
```

Output:

```text
0
1
4
9
16
```

`while` repeats as long as its condition stays true. Because the
counter changes, it is declared with `var`:

```whisper
var n = 3
while n > 0 {
    print(n)
    n = n - 1
}
```

Output:

```text
3
2
1
```

## 8. Functions: recipes you can reuse

`fn name(params) { ... }` defines a reusable recipe; `return` hands
back its result:

```whisper
fn add(a, b) {
    return a + b
}
print(add(19, 23))
```

Output:

```text
42
```

Programs that define a `fn main()` run `main` automatically.

## 9. Lists

Square brackets collect values; `print` shows them with commas:

```whisper
let xs = [3, 1, 2]
print(xs)
```

Output:

```text
[3, 1, 2]
```

## 10. Using Python libraries (`pyimport`)

Whisper programs can use the entire Python ecosystem. `pyimport`
loads a library; its functions are then called like your own:

```whisper
pyimport json
print(json.dumps({"a": 1}))
```

Output:

```text
{"a": 1}
```

If a library is missing, Whisper's error tells you the exact fix —
for example `Run: whisper pkg py-add requests` — and
`whisper doctor --py` audits everything up front.

Guardrails exist when you want them: `--no-pyimport` disables all
Python imports, and `--py-allow`/`--py-deny` restrict which modules
a program may load.

## 11. Everyday project workflow

```powershell
whisper new myapp               # scaffold a runnable project
whisper run src/main.wh         # run it
whisper test tests              # run its tests (assert lines gate)
whisper fmt src/main.wh         # format (indent style, comments kept)
whisper fmt --check src/main.wh # fail if formatting would change
whisper lint src/main.wh        # tabs, trailing space, long lines
whisper build app.wh            # standalone Python build
whisper build --js app.wh       # clean ES2022 JavaScript build
whisper repl                    # interactive: :vars :type :load :reset
```

Projects can also mix Whisper with a Python package side by side:

```powershell
whisper new pipeline --template hybrid
```

## 12. Troubleshooting

| Symptom | Fix |
|---|---|
| `whisper: command not found` | Open a **new** terminal after installing, or run `whisper doctor --py` to check the PATH entry. |
| `No module named 'requests'` | Run the `whisper pkg py-add requests` line from the error, then `whisper doctor --py` to confirm. |
| `name 'x' is not defined` | Check spelling and that the `let`/`var` line ran before its first use. |
| Loop never ends | The `while` condition never became false — make sure the counter actually changes inside the block. |
| Formatting looks different after `whisper fmt` | That is expected: pages are reindented to 4 spaces; comments are preserved. Re-run `whisper fmt --check` to confirm stability. |

## Where to go next

- `docs/TUTORIAL.md` — the guided tour.
- `docs/STDLIB_V2.md` — the standard library, recipe by recipe.
- `docs/PYIMPORT.md` — Python interop in depth.
- `docs/WEB_SCRIPTING.md` — one-file web apps.
- `docs/UI_GUIDE.md` — declarative screens and components.
