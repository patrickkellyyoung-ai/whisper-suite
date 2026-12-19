import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.web.state_sync import ReactiveSessionState


def test_reactive_session_state():
    events = []
    st = ReactiveSessionState({"count": 0})
    st.subscribe(events.append)
    frame = st.set("count", 1)
    assert "event: dom-diff" in frame
    assert '"value": 1' in frame
    assert len(events) == 1
    assert st.get("count") == 1


if __name__ == "__main__":
    test_reactive_session_state()
    print("WHISP-474_PASS")
