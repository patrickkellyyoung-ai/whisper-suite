from pathlib import Path

ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_lang")
TARGET = ROOT / "examples" / "flagship_apex_task.wh"


def test_flagship_apex_task_exists_and_valid():
    assert TARGET.exists(), f"Missing {TARGET}"
    src = TARGET.read_text(encoding="utf-8")
    assert "module flagship_apex_task" in src
    assert "struct ApexStep" in src
    assert "struct ApexPlan" in src
    assert "fn build_plan(" in src
    assert "fn execute_plan(" in src
    assert "fn main()" in src
    assert len(src.splitlines()) >= 25


if __name__ == "__main__":
    test_flagship_apex_task_exists_and_valid()
    print("WHISP-696 flagship_apex_task PASSED")
