"""ATLAS-259: Smoke test for dashboard/js/markdown.js."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MD_JS = ROOT / "dashboard" / "js" / "markdown.js"


def main() -> int:
    assert MD_JS.exists(), f"Missing {MD_JS}"
    node_script = f"""
import {{ renderMarkdown }} from {MD_JS.as_uri()!r};

const full = `# Title
| A | B |
|---|---|
| 1 | 2 |

\\`\\`\\`python
print("hi")
\\`\\`\\``;

const html = renderMarkdown(full);
if (!html.includes("<h1>Title</h1>")) throw new Error("Missing h1");
if (!html.includes("<table>") || !html.includes("<td>1</td>")) throw new Error("Missing table");
if (!html.includes('copy-code-btn') || !html.includes('data-lang="python"')) throw new Error("Missing code block");

// Streaming partial code fence (unclosed)
const partial = "```rust\\nfn main() {{";
const partialHtml = renderMarkdown(partial);
if (!partialHtml.includes("code-block streaming") || !partialHtml.includes("fn main()")) {{
  throw new Error("Partial code fence failed: " + partialHtml);
}}

console.log("ATLAS-259 PASS: Markdown + streaming partial code fence rendering verified.");
"""
    r = subprocess.run(["node", "--input-type=module", "-e", node_script], capture_output=True, text=True)
    print(r.stdout)
    if r.returncode != 0:
        print(r.stderr, file=sys.stderr)
        return r.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
