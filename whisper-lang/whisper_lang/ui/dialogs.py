"""WHISP-546: Toast alerts, dialogs & confirm modals (`ui.toast`, `ui.confirm`)."""

from __future__ import annotations

import html


def ui_toast(message: str, level: str = "info", duration_ms: int = 3000) -> str:
    return (
        f'<div class="wh-toast wh-toast-{html.escape(level)}" '
        f'data-duration="{duration_ms}" role="status">{html.escape(message)}</div>'
    )


def ui_confirm(
    title: str,
    message: str,
    confirm_label: str = "Confirm",
    cancel_label: str = "Cancel",
) -> str:
    return (
        '<dialog class="wh-confirm" open>'
        f"<h3>{html.escape(title)}</h3>"
        f"<p>{html.escape(message)}</p>"
        '<div class="wh-dialog-actions">'
        f'<button type="button" class="wh-cancel">{html.escape(cancel_label)}</button>'
        f'<button type="button" class="wh-confirm-btn">{html.escape(confirm_label)}</button>'
        "</div>"
        "</dialog>"
    )
