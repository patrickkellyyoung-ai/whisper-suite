import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.web.ws_bridge import WidgetWsBridge


def test_ws_bridge():
    bridge = WidgetWsBridge()
    bridge.on("click", lambda p: {"count": p.get("n", 0) + 1})

    resp = json.loads(bridge.handle_frame('{"type":"click","payload":{"n":4}}'))
    assert resp["ok"] is True and resp["result"]["count"] == 5

    err = json.loads(bridge.handle_frame('{"type":"unknown","payload":{}}'))
    assert err["ok"] is False


if __name__ == "__main__":
    test_ws_bridge()
    print("WHISP-493_PASS")
