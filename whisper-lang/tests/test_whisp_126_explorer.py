"""Executable Node-backed coverage for the Whisper IDE project explorer."""
from __future__ import annotations

import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXPLORER = ROOT / "ide" / "js" / "explorer.js"
IDE_PAGE = ROOT / "ide" / "index.html"


def run_contract() -> str:
    script = r'''
const assert = require("node:assert/strict");
const { ProjectFileTree, normalizePath } = require(process.argv[1]);
const tree = new ProjectFileTree([{path:"src/main.wh", content:"fn main() {}"}, {path:"README.md", content:"hello"}]);
const events = [];
tree.onChange = (event) => events.push(event);
assert.equal(normalizePath("src\\lib.wh"), "src/lib.wh");
tree.createDirectory("src/nested");
tree.createFile("src/nested/leaf.wh", "leaf");
assert.ok(tree.tree().children.some((node) => node.name === "src" && node.type === "directory"));
assert.throws(() => tree.delete("src"), /not empty/);
assert.equal(tree.rename("src", "app"), "app");
assert.equal(tree.readFile("app/main.wh"), "fn main() {}");
assert.equal(tree.readFile("app/nested/leaf.wh"), "leaf");
tree.writeFile("app/main.wh", "updated");
assert.equal(tree.readFile("app/main.wh"), "updated");
assert.throws(() => tree.createFile("../escape.wh"), /invalid segment/);
assert.throws(() => tree.createFile("C:/escape.wh"), /relative/);
assert.throws(() => tree.createDirectory("README.md/child"), /file already occupies/);
assert.throws(() => tree.rename("app", "README.md"), /already exists/);
assert.equal(tree.delete("app", {recursive:true}), true);
assert.equal(tree.readFile("app/main.wh"), undefined);
assert.equal(tree.tree().children.some((item) => item.name === "app"), false);
assert.ok(events.some((event) => event.type === "rename"));
assert.ok(events.some((event) => event.type === "delete"));
console.log("WHISP-126 PASS");
'''
    result = subprocess.run(
        ["node", "-e", script, str(EXPLORER)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode:
        raise AssertionError(f"Node contract failed ({result.returncode}):\n{result.stdout}\n{result.stderr}")
    return result.stdout.strip()


def test_project_file_tree_create_rename_delete_contract():
    page = IDE_PAGE.read_text(encoding="utf-8")
    for control in ("tree-new-file", "tree-new-folder", "tree-rename", "tree-delete"):
        assert f'id="{control}"' in page
    assert 'src="./js/explorer.js"' in page
    assert "projectTree.mount(fileList" in page
    assert run_contract() == "WHISP-126 PASS"


def main() -> int:
    print(run_contract())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
