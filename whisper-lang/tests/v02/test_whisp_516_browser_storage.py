"""WHISP-516: Browser localStorage/sessionStorage stdlib QA.

Tests the std.storage module for browser storage APIs.
"""

from __future__ import annotations

import sys

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_lang")

from whisper_lang.stdlib.browser_storage import (
    Storage,
    StorageError,
    localStorage,
    sessionStorage,
    get_storage,
)


def test_storage_instances():
    """Test that global storage instances exist."""
    assert isinstance(localStorage, Storage)
    assert isinstance(sessionStorage, Storage)
    assert localStorage._type == "localStorage"
    assert sessionStorage._type == "sessionStorage"


def test_get_storage():
    """Test get_storage function."""
    assert get_storage("localStorage") is localStorage
    assert get_storage("sessionStorage") is sessionStorage


def test_invalid_storage_type():
    """Test that invalid storage type raises error."""
    try:
        Storage("invalidStorage")
        assert False, "Expected StorageError"
    except StorageError:
        pass


def test_get_storage_invalid():
    """Test get_storage with invalid name."""
    try:
        get_storage("invalid")
        assert False, "Expected StorageError"
    except StorageError:
        pass


def test_storage_interface():
    """Test that Storage has required methods."""
    storage = Storage("localStorage")
    assert hasattr(storage, "get")
    assert hasattr(storage, "set")
    assert hasattr(storage, "delete")
    assert hasattr(storage, "clear")
    assert hasattr(storage, "keys")
    assert hasattr(storage, "length")


if __name__ == "__main__":
    test_storage_instances()
    test_get_storage()
    test_invalid_storage_type()
    test_get_storage_invalid()
    test_storage_interface()
    print("WHISP-516 PASS: Browser storage stdlib verified (5 tests)")