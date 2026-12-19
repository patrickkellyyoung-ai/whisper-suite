"""Whisper declarative UI components (F3-C): controls, display, themes."""

from .file_picker import FilePickerError, file_picker, file_picker_html

__all__ = ["FilePickerError", "file_picker", "file_picker_html"]

from .hotkeys import Hotkey, KeyboardEvent, emit_hotkey_js, hotkey
