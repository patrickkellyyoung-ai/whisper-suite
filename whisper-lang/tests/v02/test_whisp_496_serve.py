"""WHISP-496: CLI subcommand `whisper serve` wiring QA.

Tests the `whisper serve` subcommand wiring in the CLI.
"""

from __future__ import annotations

import sys

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_lang")

from whisper_lang.cli.cmd_serve import add_serve_subparser, cmd_serve


def test_serve_subparser_exists():
    """Test that the serve subparser is added correctly."""
    import argparse

    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers()
    add_serve_subparser(subparsers)

    # Parse with serve subcommand
    args = parser.parse_args(["serve", "app.wh"])
    assert args.file == "app.wh"
    assert args.host == "127.0.0.1"
    assert args.port == 8080
    assert hasattr(args, "func")


def test_serve_subparser_custom_args():
    """Test serve subparser with custom host and port."""
    import argparse

    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers()
    add_serve_subparser(subparsers)

    args = parser.parse_args(["serve", "app.wh", "--host", "0.0.0.0", "--port", "3000"])
    assert args.file == "app.wh"
    assert args.host == "0.0.0.0"
    assert args.port == 3000


def test_cmd_serve_missing_file():
    """Test cmd_serve with missing file."""
    import argparse

    class Args:
        file = "nonexistent.wh"
        host = "127.0.0.1"
        port = 8080

    # Should return error code for missing file
    result = cmd_serve(Args())
    assert result == 1


if __name__ == "__main__":
    test_serve_subparser_exists()
    test_serve_subparser_custom_args()
    test_cmd_serve_missing_file()
    print("WHISP-496 PASS: CLI serve subcommand wiring verified (3 tests)")