# Whisper `std.ui` Visual Component Gallery & Guide

## 1. Data Display (`whisper_lang/ui/data_views.py`)
- `ui.table(headers, rows)`: Structured HTML table.
- `ui.tree(node)`: Collapsible `<details>` tree view.
- `ui.badge(text, tone)`: Status pill badge.
- `ui.kpi(label, value, delta)`: Metric card.
- `ui.markdown(text)`: Lightweight Markdown block.

## 2. Dialogs & Alerts (`whisper_lang/ui/dialogs.py`)
- `ui.toast(message, level, duration_ms)`: Non-blocking notification.
- `ui.confirm(title, message)`: Modal confirmation dialog.

## 3. Terminal & Logs (`whisper_lang/ui/terminal_pane.py`)
- `TerminalPane`: Buffered command-output pane with `write()`, `clear()`, and `render()`.

## 4. Responsive Layout (`whisper_lang/ui/responsive.py`)
- Breakpoints: `mobile` (<640px), `tablet` (<1024px), `desktop` (<1280px), `wide` (>=1280px).

## 5. Desktop System Tray (`whisper_lang/ui/tray.py`)
- `SystemTrayApp`: Minimize/restore and tray menu actions.
