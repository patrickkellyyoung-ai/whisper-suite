"""WHISP-544: accessible picker markup and executable selection/drop handlers."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ui.core import VNode, render_html
from whisper_lang.ui.file_picker import FilePickerError, file_picker, file_picker_html

PASS_TOKEN = "WHISP-544 PASS"


def test_picker_is_accessible_native_input_with_safe_attributes() -> None:
    node = file_picker("attachments", label="Attach <files>", widget_id="attach",
                       accept=".pdf,image/*", max_files=4, max_bytes=2048,
                       required=True)
    assert isinstance(node, VNode) and node.props["data-wh-widget"] == "file-picker"
    drop, file_input, status, listing = node.children
    assert drop.props["role"] == "button" and drop.props["tabindex"] == "0"
    assert "ondrop" in drop.props and "onkeydown" in drop.props
    assert file_input.props["type"] == "file" and file_input.props["multiple"] is True
    assert file_input.props["required"] is True and file_input.props["accept"] == ".pdf,image/*"
    assert status.props["aria-live"] == "polite" and listing.tag == "ul"

    markup = render_html(node)
    assert 'data-wh-widget="file-picker"' in markup
    assert 'aria-label="Attach &lt;files&gt;. Browse or drop files here."' in markup
    assert 'name="attachments"' in markup and 'accept=".pdf,image/*"' in markup
    assert 'aria-describedby="attach-hint attach-status"' in markup
    assert "Choose at most" in markup and "DataTransfer" in markup
    assert "<script>" not in markup

    folder = file_picker("folder", widget_id="folder", directory=True)
    assert folder.props["data-max-files"] == "1000"
    assert folder.children[1].props["webkitdirectory"] is True
    assert folder.children[1].props["multiple"] is True
    assert 'data-max-files="1"' in file_picker_html()


def test_invalid_picker_options_are_rejected() -> None:
    for kwargs in (
        {"name": "../secret"}, {"widget_id": "bad id"}, {"accept": "image/png,,.jpg"},
        {"accept": "javascript:alert(1)"}, {"max_files": 0}, {"max_bytes": -1},
        {"directory": "yes"}, {"label": "   "},
    ):
        with pytest.raises(FilePickerError):
            file_picker(**kwargs)


def test_generated_handlers_execute_selection_validation_keyboard_and_drop() -> None:
    node = shutil.which("node")
    assert node is not None, "Node.js is required for the picker interaction test"
    vnode = file_picker("uploads", widget_id="upload", max_files=2, max_bytes=10)
    drop, input_node, _status, _list = vnode.children
    script = f'''
const assert = require("node:assert/strict");
const onchange = {json.dumps(input_node.props["onchange"])};
const ondrop = {json.dumps(drop.props["ondrop"])};
const onkeydown = {json.dumps(drop.props["onkeydown"])};
class FakeDataTransfer{{constructor(){{this._files=[];this.items={{add:file=>this._files.push(file)}}}}get files(){{return this._files}}}}\nglobal.DataTransfer=FakeDataTransfer;\nglobal.Event=class{{constructor(type,options){{this.type=type;this.bubbles=options.bubbles}}}};\nconst items=[];
const list={{replaceChildren(){{items.length=0}}, appendChild(item){{items.push(item)}}}};
const status={{textContent:"", setAttribute(name,value){{this[name]=value}}}};
const root={{dataset:{{maxFiles:"2",maxBytes:"10"}},querySelector(selector){{
  if(selector==="[data-wh-file-list]")return list;
  if(selector==="[data-wh-file-status]")return status;
  if(selector==="[data-wh-file-input]")return input;
  throw new Error(selector);
}}}};
const input={{files:[{{name:"a.txt",size:4}},{{name:"b.txt",size:6}}],closest(){{return root}},
  setCustomValidity(value){{this.validationMessage=value}},reportValidity(){{this.reported=true}},
  dispatchEvent(event){{assert.equal(event.type,"change");new Function(onchange).call(this);return true;}}}};
global.document={{createElement(tag){{return {{tag,textContent:""}}}},getElementById(id){{
  assert.equal(id,"upload-input");return {{click(){{this.clicked=true}}}};
}}}};
new Function(onchange).call(input);
assert.equal(status.textContent,"2 file(s) selected.");
assert.equal(items.length,2);
assert.equal(input.validationMessage,"");
input.files=[{{name:"large.bin",size:11}},{{name:"second",size:1}},{{name:"third",size:1}}];
new Function(onchange).call(input);
assert.match(input.validationMessage,/at most 2/);
assert.match(input.validationMessage,/larger than the 10 byte limit/);
assert.equal(input.reported,true);

let prevented=false, active=false, clicked=false;
const zone={{dataset:{{inputId:"upload-input"}},closest(){{return root}},
  classList:{{add(){{active=true}},remove(){{active=false}}}}}};
new Function("event",onkeydown).call(zone,{{key:"Enter",preventDefault(){{prevented=true}}}});
assert.equal(prevented,true);
new Function("event",ondrop).call(zone,{{preventDefault(){{prevented=true}},dataTransfer:{{
  files:[{{name:"drop.txt",size:3}}]
}}}});
assert.equal(input.files.length,1);
assert.equal(items.length,1);
console.log("NODE_WHISP_PICKER_OK");
'''
    proc = subprocess.run([node, "-e", script], capture_output=True, text=True,
                          encoding="utf-8", timeout=10)
    assert proc.returncode == 0, proc.stderr
    assert "NODE_WHISP_PICKER_OK" in proc.stdout


def main() -> None:
    result = pytest.main([str(Path(__file__).resolve()), "-q", "-p", "no:cacheprovider"])
    if result != 0:
        raise SystemExit(int(result))
    print(PASS_TOKEN)


if __name__ == "__main__":
    main()
