/* WHISP-619: Whisper IDE v2 project templates wizard.
 * Pure generator: given a template kind and a project name, returns the file map
 * (relative path -> content) for a new Whisper project. No DOM, no filesystem access,
 * so the IDE wizard and the tests share one implementation. */

export const TEMPLATE_KINDS = Object.freeze(["cli", "web-app", "gui", "ai", "native"]);

const NAME_RE = /^[a-z][a-z0-9_-]{0,63}$/;

export function validateProjectName(name) {
  if (typeof name !== "string" || !NAME_RE.test(name)) {
    throw new TypeError("project name must match ^[a-z][a-z0-9_-]{0,63}$");
  }
  return name;
}

const DESCRIPTIONS = {
  "cli": "Command-line tool",
  "web-app": "Web application served by whisper serve",
  "gui": "Desktop GUI application using std.ui",
  "ai": "AI-assisted program with a mock provider",
  "native": "Native binary built from Whisper source",
};

function manifest(name, kind) {
  return [
    `name = "${name}"`,
    `version = "0.1.0"`,
    `template = "${kind}"`,
    `entry = "src/main.wh"`,
    "",
  ].join("\n");
}

const BODIES = {
  "cli": [
    "fn greet(who):",
    "    return \"hello, \" + who",
    "",
    "fn main():",
    "    print(greet(\"world\"))",
    "",
  ].join("\n"),
  "web-app": [
    "import std.ui",
    "",
    "fn page(title):",
    "    return \"<h1>\" + title + \"</h1>\"",
    "",
    "fn main():",
    "    print(page(\"home\"))",
    "",
  ].join("\n"),
  "gui": [
    "import std.ui",
    "",
    "fn main():",
    "    let window = ui.window(\"app\")",
    "    print(window)",
    "",
  ].join("\n"),
  "ai": [
    "import ai",
    "",
    "fn ask(prompt):",
    "    return ai.complete(prompt)",
    "",
    "fn main():",
    "    print(ask(\"summarise the project\"))",
    "",
  ].join("\n"),
  "native": [
    "fn square(x):",
    "    return x * x",
    "",
    "fn main():",
    "    print(square(12))",
    "",
  ].join("\n"),
};

export function templateFiles(kind, name) {
  if (!TEMPLATE_KINDS.includes(kind)) throw new RangeError(`unknown template kind: ${kind}`);
  validateProjectName(name);
  const readme = `# ${name}\n\n${DESCRIPTIONS[kind]}.\n\nRun with: whisper run src/main.wh\n`;
  return {
    "whisper.toml": manifest(name, kind),
    "README.md": readme,
    "src/main.wh": BODIES[kind],
    ".gitignore": "build/\n*.log\n",
  };
}

export function describeTemplates() {
  return TEMPLATE_KINDS.map(kind => ({kind, description: DESCRIPTIONS[kind]}));
}

export function wizardPlan(kind, name) {
  const files = templateFiles(kind, name);
  return {kind, name, fileCount: Object.keys(files).length, files: Object.keys(files).sort()};
}
