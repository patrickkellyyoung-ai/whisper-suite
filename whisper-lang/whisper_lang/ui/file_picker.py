"""Accessible native-style file and folder picker for ``std.ui``.

``file_picker`` returns a VNode containing a real ``<input type=file>`` plus a
keyboard- and drag/drop-accessible target. Client-side count/size limits are
user feedback only; servers must still validate uploaded content themselves.
"""

from __future__ import annotations

import re
from typing import Any

from whisper_lang.ui.core import VNode, h, render_html

__all__ = ["PASS_TOKEN", "FilePickerError", "file_picker", "file_picker_html"]

PASS_TOKEN = "WHISP-544 PASS"
_IDENTIFIER = re.compile(r"^[A-Za-z][A-Za-z0-9_.:-]{0,127}$")
_ACCEPT_TOKEN = re.compile(r"^(?:\.[A-Za-z0-9][A-Za-z0-9.+_-]{0,31}|[A-Za-z0-9!#$&^_.+-]+/(?:\*|[A-Za-z0-9!#$&^_.+-]+))$")


class FilePickerError(ValueError):
    """Invalid picker id, input name, accepted type or limits."""


_ON_CHANGE = r'''const root=this.closest('[data-wh-widget="file-picker"]');
const files=Array.from(this.files||[]), list=root.querySelector('[data-wh-file-list]');
const status=root.querySelector('[data-wh-file-status]'), maxFiles=Number(root.dataset.maxFiles),
maxBytes=Number(root.dataset.maxBytes), problems=[];
if(files.length>maxFiles)problems.push(`Choose at most ${maxFiles} file(s).`);
for(const file of files){if(file.size>maxBytes)problems.push(`${file.name} is larger than the ${maxBytes} byte limit.`)}
list.replaceChildren();for(const file of files){const li=document.createElement('li');
li.textContent=`${file.name} (${new Intl.NumberFormat().format(file.size)} bytes)`;list.appendChild(li)}
this.setCustomValidity(problems.join(' '));
status.textContent=problems.length?problems.join(' '):files.length?`${files.length} file(s) selected.`:'No files selected.';
status.setAttribute('role',problems.length?'alert':'status');
if(typeof this.reportValidity==='function'&&problems.length)this.reportValidity();'''

_ON_KEYDOWN = r'''if(event.key==='Enter'||event.key===' '){event.preventDefault();
const input=document.getElementById(this.dataset.inputId);if(input)input.click()}'''

_ON_DRAGOVER = r'''event.preventDefault();this.classList.add('wh-file-drop-active');'''
_ON_DRAGLEAVE = r'''event.preventDefault();this.classList.remove('wh-file-drop-active');'''

_ON_DROP = r'''event.preventDefault();this.classList.remove('wh-file-drop-active');
const root=this.closest('[data-wh-widget="file-picker"]'),input=root.querySelector('[data-wh-file-input]'),
transfer=event.dataTransfer;if(!transfer||!input)return;
const files=Array.from(transfer.files||[]);if(!files.length)return;
try{const merged=new DataTransfer();for(const file of files)merged.items.add(file);
input.files=merged.files;input.dispatchEvent(new Event('change',{bubbles:true}))}
catch(error){const status=root.querySelector('[data-wh-file-status]');
status.textContent='This browser could not attach the dropped files. Use the Browse button.';
status.setAttribute('role','alert')}'''


def _accept_value(accept: str) -> str:
    if not isinstance(accept, str):
        raise FilePickerError("accept must be a comma-separated string")
    parts = accept.split(",") if accept else []
    if any(not part.strip() for part in parts):
        raise FilePickerError("invalid accept list")
    tokens = [part.strip() for part in parts]
    if any(not _ACCEPT_TOKEN.fullmatch(token) for token in tokens):
        raise FilePickerError("accept entries must be file extensions or MIME types")
    return ",".join(tokens)


def file_picker(
    name: str = "files",
    *,
    label: str = "Choose files",
    widget_id: str = "file-picker",
    accept: str = "",
    max_files: int | None = None,
    max_bytes: int = 10 * 1024 * 1024,
    required: bool = False,
    directory: bool = False,
) -> VNode:
    """Build an accessible picker VNode with native browse and drop support.

    ``max_files`` greater than one enables multiple selection. Set
    ``directory=True`` to enable Chromium's directory selection affordance.
    Browser size/count checks improve feedback and are not server validation.
    """
    if not isinstance(name, str) or not _IDENTIFIER.fullmatch(name):
        raise FilePickerError("name must be a simple HTML form field name")
    if not isinstance(widget_id, str) or not _IDENTIFIER.fullmatch(widget_id):
        raise FilePickerError("widget_id must be a simple HTML id")
    if not isinstance(label, str) or not label.strip():
        raise FilePickerError("label must be non-empty text")
    if max_files is None:
        max_files = 1000 if directory else 1
    if type(max_files) is not int or max_files < 1 or max_files > 1000:
        raise FilePickerError("max_files must be an integer from 1 to 1000")
    if type(max_bytes) is not int or max_bytes < 1 or max_bytes > 2**53 - 1:
        raise FilePickerError("max_bytes must be a positive safe integer")
    if not isinstance(required, bool) or not isinstance(directory, bool):
        raise FilePickerError("required and directory must be booleans")
    accept = _accept_value(accept)
    input_id = f"{widget_id}-input"
    multiple = max_files > 1 or directory
    input_props: dict[str, Any] = {
        "id": input_id,
        "name": name,
        "type": "file",
        "className": "wh-file-input",
        "data-wh-file-input": "",
        "aria-describedby": f"{widget_id}-hint {widget_id}-status",
        "onchange": _ON_CHANGE,
        "style": {
            "position": "absolute", "width": "1px", "height": "1px",
            "padding": "0", "margin": "-1px", "overflow": "hidden",
            "clip": "rect(0, 0, 0, 0)", "white-space": "nowrap",
            "border": "0",
        },
    }
    if accept:
        input_props["accept"] = accept
    if multiple:
        input_props["multiple"] = True
    if directory:
        input_props["webkitdirectory"] = True
    if required:
        input_props["required"] = True

    drop_target = h(
        "label",
        {
            "className": "wh-file-drop",
            "for": input_id,
            "role": "button",
            "tabindex": "0",
            "aria-label": f"{label}. Browse or drop files here.",
            "data-input-id": input_id,
            "ondragover": _ON_DRAGOVER,
            "ondragleave": _ON_DRAGLEAVE,
            "ondrop": _ON_DROP,
            "onkeydown": _ON_KEYDOWN,
        },
        h("span", {"className": "wh-file-drop-title"}, label),
        h("span", {"className": "wh-file-drop-hint", "id": f"{widget_id}-hint"},
          "Browse to choose" if not accept else f"Browse to choose · {accept}"),
    )
    status = h("p", {"id": f"{widget_id}-status", "data-wh-file-status": "",
                      "className": "wh-file-status", "role": "status", "aria-live": "polite"},
               "No files selected.")
    listing = h("ul", {"data-wh-file-list": "", "className": "wh-file-list", "aria-label": "Selected files"})
    return h("div", {
        "id": widget_id,
        "className": "wh-file-picker",
        "data-wh-widget": "file-picker",
        "data-max-files": str(max_files),
        "data-max-bytes": str(max_bytes),
    }, drop_target, h("input", input_props), status, listing)


def file_picker_html(*args: Any, **kwargs: Any) -> str:
    """Render :func:`file_picker` to standalone HTML."""
    return render_html(file_picker(*args, **kwargs))


def main() -> int:
    markup = file_picker_html("attachments", label="Attach files", widget_id="attachments",
                              accept=".pdf,image/*", max_files=4, max_bytes=2_000_000,
                              required=True)
    assert 'data-wh-widget="file-picker"' in markup
    assert 'type="file"' in markup and "ondrop" in markup and "onkeydown" in markup
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
