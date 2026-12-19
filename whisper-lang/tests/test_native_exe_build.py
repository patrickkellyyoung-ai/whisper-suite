"""Smoke & integration test for multi-module native .exe compilation via `whisper build -o app.exe`."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def test_multimodule_typed_json_native_exe(tmp_path: Path) -> None:
    models = tmp_path / "models.wh"
    models.write_text(
        "type Item:\n"
        "    name: String\n"
        "    qty: Int\n"
        "    price: Int\n"
        "\n"
        "fun item_total(it: Item) -> Int:\n"
        "    return it.qty * it.price\n",
        encoding="utf-8",
    )
    main = tmp_path / "main.wh"
    main.write_text(
        "import models\n"
        "\n"
        "fun main():\n"
        '    let a = Item("Widget", 4, 25)\n'
        "    let total = item_total(&a)\n"
        "    assert total == 100\n"
        "    print(json.dumps(a))\n",
        encoding="utf-8",
    )
    exe = tmp_path / "inventory.exe"
    build = subprocess.run(
        [sys.executable, "-m", "whisper_lang.cli.main", "build", str(main), "-o", str(exe)],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert build.returncode == 0, f"build failed: {build.stdout}\n{build.stderr}"
    assert exe.is_file() and exe.stat().st_size > 10_000

    # Run the compiled native .exe directly outside the repo with zero Python dependency
    run = subprocess.run([str(exe)], cwd=str(tmp_path), capture_output=True, text=True, timeout=20)
    assert run.returncode == 0, f"exe failed: {run.stderr}"
    parsed = json.loads(run.stdout.strip())
    assert parsed == {"name": "Widget", "qty": 4, "price": 25}
