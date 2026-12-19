"""WHISP-488: modal dialog renders and reports confirm or cancel."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.web.modal_widget import ModalError, decide, modal  # noqa: E402

TOKEN = "WHISP_488_OK"


def test_open_modal_confirm_and_cancel() -> None:
    markup = modal(
        "Delete file?",
        "This cannot be undone.",
        confirm="Delete",
        cancel="Keep",
        open_=True,
        on_confirm="do_delete",
        on_cancel="do_keep",
    )
    assert 'data-wh-widget="modal"' in markup and " open>" in markup
    assert ">Delete file?</h2>" in markup
    assert ">Delete</button>" in markup and ">Keep</button>" in markup
    assert decide(markup, "confirm") == "do_delete"
    assert decide(markup, "cancel") == "do_keep"
    escaped = modal("A <b>", "ok")
    assert "&lt;b&gt;" in escaped


def test_blank_title_and_unknown_action() -> None:
    try:
        modal("  ", "body")
    except ModalError as exc:
        assert "title" in str(exc)
    else:
        raise AssertionError("blank title was accepted")
    markup = modal("Sure?", "Continue")
    try:
        decide(markup, "maybe")
    except ModalError as exc:
        assert "maybe" in str(exc)
        return
    raise AssertionError("unknown action was accepted")


def main() -> int:
    import pytest
    rc = pytest.main([__file__, "-q"])
    if rc != 0:
        print("FAIL modal")
        return int(rc) or 1
    print("PASS modal=2")
    print(TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
