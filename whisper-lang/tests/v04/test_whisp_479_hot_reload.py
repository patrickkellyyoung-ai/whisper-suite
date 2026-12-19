import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.web.hot_reload import HotReloadWatcher


def test_hot_reload_watcher():
    with tempfile.TemporaryDirectory() as tmp:
        app_wh = Path(tmp) / "app.wh"
        app_wh.write_text("fn main() { return 1 }\n", encoding="utf-8")

        watcher = HotReloadWatcher(tmp)
        assert watcher.scan() == []

        app_wh.write_text("fn main() { return 2 }\n", encoding="utf-8")
        changed = watcher.scan()
        assert changed == [app_wh]
        sse = watcher.sse_reload_event(changed)
        assert "event: reload" in sse and "app.wh" in sse


if __name__ == "__main__":
    test_hot_reload_watcher()
    print("WHISP-479_PASS")
