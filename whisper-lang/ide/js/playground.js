/* WHISP-622: Whisper IDE v2 beginner playground.
 * Ten interactive starter snippets. Each has a stable id, a title, a short lesson
 * and Whisper source with the output it must produce. The playground never
 * executes code itself: callers pass a runner (run(source) -> output string), so the
 * same catalog works in the IDE, in tests, and in the CLI. */

export const SNIPPETS = Object.freeze([
  {id: "hello", title: "Hello, world", lesson: "print writes a line to output.",
    code: 'print("hello, world")', expected: "hello, world"},
  {id: "variables", title: "Variables", lesson: "let binds a name to a value.",
    code: 'let name = "Whisper"\nprint(name)', expected: "Whisper"},
  {id: "arithmetic", title: "Arithmetic", lesson: "Numbers support + - * and parentheses.",
    code: "print((2 + 3) * 4)", expected: "20"},
  {id: "strings", title: "Strings", lesson: "Strings join with +.",
    code: 'print("log" + "ic")', expected: "logic"},
  {id: "functions", title: "Functions", lesson: "fn defines a reusable function.",
    code: 'fn double(x):\n    return x * 2\n\nprint(double(21))', expected: "42"},
  {id: "lists", title: "Lists", lesson: "[...] builds a list; len counts its items.",
    code: "print(len([10, 20, 30]))", expected: "3"},
  {id: "map", title: "Map over a list", lesson: "map applies a lambda to each item.",
    code: "print(map(lambda x: x + 1, [1, 2, 3]))", expected: "[2, 3, 4]"},
  {id: "sorting", title: "Sorting", lesson: "sorted returns a new ordered list.",
    code: "print(sorted([3, 1, 2]))", expected: "[1, 2, 3]"},
  {id: "filter", title: "Filter", lesson: "filter keeps items where the lambda is true.",
    code: "print(filter(lambda x: x > 1, [1, 2, 3]))", expected: "[2, 3]"},
  {id: "zip", title: "Zip pairs", lesson: "zip pairs items from two lists.",
    code: "print(zip([1, 2], [\"a\", \"b\"]))", expected: "[(1, 'a'), (2, 'b')]"},
]);

export function listSnippets() {
  return SNIPPETS.map(({id, title, lesson}) => ({id, title, lesson}));
}

export function getSnippet(id) {
  const found = SNIPPETS.find(s => s.id === id);
  if (!found) throw new RangeError(`unknown snippet: ${id}`);
  return {...found};
}

export function normalizeOutput(text) {
  return String(text).replace(/\r\n/g, "\n").trimEnd();
}

export async function runSnippet(id, run) {
  if (typeof run !== "function") throw new TypeError("run(source) must be a function");
  const snippet = getSnippet(id);
  let output;
  try {
    output = normalizeOutput(await run(snippet.code));
  } catch (err) {
    return {id, ok: false, output: "", error: err instanceof Error ? err.message : String(err)};
  }
  return {id, ok: output === snippet.expected, output, error: null};
}

export async function runAll(run) {
  const results = [];
  for (const s of SNIPPETS) results.push(await runSnippet(s.id, run));
  const passed = results.filter(r => r.ok).length;
  return {passed, total: results.length, results};
}
