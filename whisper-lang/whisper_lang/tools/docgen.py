import os
import re
import sys
import argparse
import json
from pathlib import Path

class WhisperParser:
    def __init__(self, content):
        self.content = content
        self.data = {"classes": [], "functions": []}

    def parse(self):
        # Regex for class: class Name:
        class_pattern = re.compile(r'^class\s+(\w+):', re.MULTILINE)
        # Regex for func: func name(args):
        func_pattern = re.compile(r'^func\s+(\w+)\s*\((.*?)\):', re.MULTILINE)
        # Regex for docstring: # doc
        doc_pattern = re.compile(r'^\s*#\s*(.*)', re.MULTILINE)

        lines = self.content.splitlines()
        
        current_class = None
        
        for i, line in enumerate(lines):
            class_match = class_pattern.match(line)
            if class_match:
                current_class = class_match.group(1)
                self.data["classes"].append({"name": current_class, "doc": self._get_doc(lines, i)})
                continue

            func_match = func_pattern.match(line)
            if func_match:
                name = func_match.group(1)
                args = func_match.group(2)
                doc = self._get_doc(lines, i)
                if current_class:
                    self.data["classes"][-1]["methods"] = self.data["classes"][-1].get("methods", [])
                    self.data["classes"][-1]["methods"].append({"name": name, "args": args, "doc": doc})
                else:
                    self.data["functions"].append({"name": name, "args": args, "doc": doc})

        return self.data

    def _get_doc(self, lines, index):
        doc = ""
        for j in range(index + 1, min(index + 5, len(lines))):
            match = re.match(r'^\s*#\s*(.*)', lines[j])
            if match:
                doc += match.group(1).strip() + " "
            else:
                break
        return doc.strip()

class DocGenerator:
    def __init__(self, data, output_dir):
        self.data = data
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_md(self):
        md_path = self.output_dir / "api.md"
        with open(md_path, "w", encoding="utf-8") as f:
            f.write("# API Documentation\n\n")
            f.write("## Functions\n\n")
            for func in self.data["functions"]:
                f.write(f"### func {func['name']}({func['args']})\n")
                f.write(f"{func['doc']}\n\n")
            
            f.write("## Classes\n\n")
            for cls in self.data["classes"]:
                f.write(f"### class {cls['name']}\n")
                f.write(f"{cls['doc']}\n\n")
                for m in cls.get("methods", []):
                    f.write(f"#### {m['name']}({m['args']})\n")
                    f.write(f"{m['doc']}\n\n")
        return md_path

    def generate_html(self):
        html_path = self.output_dir / "index.html"
        content_json = json.dumps(self.data)
        
        html_template = f"""
<!DOCTYPE html>
<html>
<head>
    <title>Whisper API Docs</title>
    <style>
        body {{ font-family: sans-serif; line-height: 1.6; max-width: 800px; margin: auto; padding: 20px; background: #f4f4f4; }}
        .card {{ background: white; padding: 15px; margin-bottom: 10px; border-radius: 5px; box-shadow: 0 2px 5px rgba(0,0,0,0.1); }}
        input {{ width: 100%; padding: 10px; margin-bottom: 20px; }}
        code {{ background: #eee; padding: 2px 4px; }}
    </style>
</head>
<body>
    <h1>Whisper API Documentation</h1>
    <input type="text" id="search" placeholder="Search functions or classes..." onkeyup="search()">
    <div id="content"></div>

    <script>
        const data = {content_json};
        function render() {{
            let html = '';
            data.functions.forEach(f => {{
                html += `<div class="card search-item"><h3>func ${{{{f.name}}}}(<small>${{{{f.args}}}}</small>)</h3><p>${{{{f.doc}}}}</p></div>`;
            }});
            data.classes.forEach(c => {{
                html += `<div class="card search-item"><h3>class ${{{{c.name}}}}</h3><p>${{{{c.doc}}}}</p>`;
                (c.methods || []).forEach(m => {{
                    html += `<div style="margin-left:20px;"><h4>${{{{m.name}}}}(<small>${{{{m.args}}}}</small>)</h4><p>${{{{m.doc}}}}</p></div>`;
                }});
                html += '</div>';
            }});
            document.getElementById('content').innerHTML = html;
        }}

        function search() {{
            let val = document.getElementById('search').value.toLowerCase();
            let items = document.getElementsByClassName('search-item');
            for (let i = 0; i < items.length; i++) {{
                items[i].style.display = items[i].innerText.toLowerCase().includes(val) ? '' : 'none';
            }}
        }}
        render();
    </script>
</body>
</html>
"""
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(html_template)
        return html_path

def main():
    parser = argparse.ArgumentParser(description="Whisper Language Doc Generator")
    parser.add_argument("input", help="Input .wh file")
    parser.add_argument("output", help="Output directory")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Error: {args.input} not found")
        sys.exit(1)

    with open(args.input, "r", encoding="utf-8") as f:
        content = f.read()

    parser_obj = WhisperParser(content)
    data = parser_obj.parse()

    gen = DocGenerator(data, args.output)
    gen.generate_md()
    gen.generate_html()

if __name__ == "__main__":
    # Self-test logic
    import tempfile
    
    test_content = """
# Global utility function
func hello(name):
    # Returns a greeting

class User:
    # Represents a system user
    func login(user, pass):
        # Authenticates user
"""
    
    with tempfile.TemporaryDirectory() as tmpdir:
        input_file = os.path.join(tmpdir, "test.wh")
        out_dir = os.path.join(tmpdir, "out")
        
        with open(input_file, "w") as f:
            f.write(test_content)
            
        # Run logic
        parser_obj = WhisperParser(test_content)
        data = parser_obj.parse()
        gen = DocGenerator(data, out_dir)
        md_p = gen.generate_md()
        html_p = gen.generate_html()
        
        # Verify
        assert os.path.exists(md_p)
        assert os.path.exists(html_p)
        assert "class User" in open(md_p).read()
        assert "func hello" in open(md_p).read()
        
        # CLI test
        sys.argv = ["docgen.py", input_file, out_dir]
        main()

    print("DOCGEN_OK")
