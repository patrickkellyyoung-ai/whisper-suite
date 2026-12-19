"""Modal dialog and confirmation prompt for `web.modal`."""
from __future__ import annotations

import html


class ModalError(ValueError):
    pass


def modal(
    title: str,
    body: str,
    *,
    confirm: str = "Confirm",
    cancel: str = "Cancel",
    open_: bool = False,
    widget_id: str = "modal",
    on_confirm: str = "",
    on_cancel: str = "",
) -> str:
    if not str(title).strip():
        raise ModalError("modal title is required")
    if not str(confirm).strip() or not str(cancel).strip():
        raise ModalError("confirm and cancel labels are required")
    esc_id = html.escape(widget_id, quote=True)
    open_attr = " open" if open_ else ""
    return (
        f'<dialog id="{esc_id}" data-wh-widget="modal"{open_attr}>'
        f"<h2>{html.escape(title)}</h2>"
        f"<p>{html.escape(body)}</p>"
        f'<button type="button" data-wh-modal-action="confirm" data-wh-callback="{html.escape(on_confirm, quote=True)}">{html.escape(confirm)}</button>'
        f'<button type="button" data-wh-modal-action="cancel" data-wh-callback="{html.escape(on_cancel, quote=True)}">{html.escape(cancel)}</button>'
        "</dialog>"
    )


def decide(markup: str, action: str) -> str:
    """Return the callback named on the confirm or cancel button."""
    if action not in {"confirm", "cancel"}:
        raise ModalError(f"unknown modal action {action!r}")
    needle = f'data-wh-modal-action="{action}"'
    at = markup.find(needle)
    if at < 0:
        raise ModalError("markup is not a modal dialog")
    key = 'data-wh-callback="'
    start = markup.find(key, at)
    if start < 0:
        raise ModalError("modal button has no callback")
    start += len(key)
    end = markup.find('"', start)
    return html.unescape(markup[start:end])
