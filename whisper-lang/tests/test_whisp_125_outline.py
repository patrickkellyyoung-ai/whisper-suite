from pathlib import Path
import shutil
import subprocess


def test_outline_navigator():
    js_path = Path(__file__).resolve().parent.parent / "ide" / "js" / "outline.js"
    assert js_path.exists(), f"Missing {js_path}"
    content = js_path.read_text(encoding="utf-8")
    assert "class SymbolOutlineNavigator" in content
    assert "textDocument/documentSymbol" in content
    assert "textDocument/definition" in content

    node = shutil.which("node")
    if node:
        script = f"""
const {{ SymbolOutlineNavigator }} = require({str(js_path)!r});
(async () => {{
  const fakeLsp = {{
    async request(method, params) {{
      if (method === "textDocument/documentSymbol") {{
        return [{{ name: "main", kind: "function", line: 1 }}, {{ name: "Point", kind: "struct", line: 10 }}];
      }}
      if (method === "textDocument/definition") {{
        return {{ uri: params.textDocument.uri, line: 10, character: 0 }};
      }}
    }}
  }};
  const nav = new SymbolOutlineNavigator(fakeLsp);
  const syms = await nav.fetchDocumentSymbols("file:///main.wh");
  if (syms.length !== 2) throw new Error("expected 2 symbols");
  if (nav.filterSymbols("poi").length !== 1) throw new Error("filterSymbols failed");
  const def = await nav.goToDefinition("file:///main.wh", 3, 4);
  if (def.line !== 10) throw new Error("goToDefinition failed");
  console.log("NODE_OK");
}})().catch((e) => {{ console.error(e); process.exit(1); }});
"""
        proc = subprocess.run([node, "-e", script], capture_output=True, text=True, check=True)
        assert "NODE_OK" in proc.stdout


if __name__ == "__main__":
    test_outline_navigator()
    print("WHISP-125_PASS")
