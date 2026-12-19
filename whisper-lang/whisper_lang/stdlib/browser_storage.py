"""WHISP-516: Browser `localStorage` / `sessionStorage` Whisper stdlib (`std.storage`).

Provides a Whisper stdlib module for browser storage APIs.
Works in both VM (with JS interop) and native JS compilation targets.
"""

from __future__ import annotations

from __future__ import annotations


class StorageError(Exception):
    """Raised when storage operations fail."""


class Storage:
    """Wrapper for browser localStorage or sessionStorage."""

    def __init__(self, storage_type: str = "localStorage") -> None:
        if storage_type not in ("localStorage", "sessionStorage"):
            raise StorageError(f"Invalid storage type: {storage_type}")
        self._type = storage_type

    def get(self, key: str) -> Optional[str]:
        """Get a value by key. Returns None if not found."""
        # In VM: uses JS interop
        # In JS: uses native localStorage/sessionStorage
        return self._js_get(key)

    def set(self, key: str, value: str) -> None:
        """Set a key-value pair."""
        self._js_set(key, value)

    def delete(self, key: str) -> None:
        """Delete a key."""
        self._js_delete(key)

    def clear(self) -> None:
        """Clear all keys."""
        self._js_clear()

    def keys(self) -> list[str]:
        """Return all keys."""
        return self._js_keys()

    def length(self) -> int:
        """Return number of stored items."""
        return self._js_length()

    # JS interop methods (implemented differently per target)
    def _js_get(self, key: str) -> Optional[str]:
        raise NotImplementedError("JS interop not available in this context")

    def _js_set(self, key: str, value: str) -> None:
        raise NotImplementedError("JS interop not available in this context")

    def _js_delete(self, key: str) -> None:
        raise NotImplementedError("JS interop not available in this context")

    def _js_clear(self) -> None:
        raise NotImplementedError("JS interop not available in this context")

    def _js_keys(self) -> list[str]:
        raise NotImplementedError("JS interop not available in this context")

    def _js_length(self) -> int:
        raise NotImplementedError("JS interop not available in this context")


# Global instances
localStorage = Storage("localStorage")
sessionStorage = Storage("sessionStorage")


def get_storage(name: str) -> Storage:
    """Get a storage instance by name."""
    if name == "localStorage":
        return localStorage
    if name == "sessionStorage":
        return sessionStorage
    raise StorageError(f"Unknown storage: {name}")


__all__ = [
    "Storage",
    "StorageError",
    "localStorage",
    "sessionStorage",
    "get_storage",
]
