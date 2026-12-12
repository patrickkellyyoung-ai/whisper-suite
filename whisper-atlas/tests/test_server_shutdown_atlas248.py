"""ATLAS-248: the HTTP server drains accepted work before final teardown."""

import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.api.server import _Handler, create_server  # noqa: E402
from atlas.lifecycle import RuntimeState  # noqa: E402


class GracefulShutdownTests(unittest.TestCase):
    def test_shutdown_stops_accepting_and_waits_for_active_handler_and_cleanup(self):
        entered = threading.Event()
        release = threading.Event()
        hook_calls = []
        lifecycle = RuntimeState()
        lifecycle.initialize()
        lifecycle.ready()
        server = create_server(runtime_state=lifecycle,
                               shutdown_hook=lambda: hook_calls.append(server.active_requests))

        class SlowHandler(_Handler):
            def do_GET(self):
                self.close_connection = True
                if self.path != "/slow":
                    return super().do_GET()
                entered.set()
                if not release.wait(5):
                    self._send_json(504, {"error": "test_timeout"}, "/slow")
                    return
                self._send_json(200, {"finished": True}, "/slow")

        server.RequestHandlerClass = SlowHandler
        base = f"http://127.0.0.1:{server.server_address[1]}"
        serve_thread = threading.Thread(target=server.serve_forever, daemon=True)
        serve_thread.start()

        response = {}

        def fetch_slow():
            try:
                with urllib.request.urlopen(base + "/slow", timeout=5) as result:
                    response["status"] = result.status
                    response["body"] = result.read()
            except Exception as exc:  # retained for a useful assertion in the test thread
                response["error"] = exc

        request_thread = threading.Thread(target=fetch_slow)
        request_thread.start()
        self.assertTrue(entered.wait(2), "handler never started")
        self.assertEqual(server.active_requests, 1)

        shutdown_result = {}
        shutdown_thread = threading.Thread(
            target=lambda: shutdown_result.setdefault("drained", server.shutdown_gracefully()),
        )
        shutdown_thread.start()
        serve_thread.join(2)
        self.assertFalse(serve_thread.is_alive(), "serve loop kept accepting work")
        self.assertTrue(shutdown_thread.is_alive(), "shutdown returned before the slow request finished")
        self.assertEqual(server.active_requests, 1)
        self.assertEqual(hook_calls, [], "resource cleanup ran before accepted work drained")
        self.assertEqual(lifecycle.state, "STOPPING")

        # Once shutdown has closed the listening socket, a new request cannot
        # enter the work queue while the accepted request is still running.
        with self.assertRaises((OSError, urllib.error.URLError)):
            urllib.request.urlopen(base + "/health", timeout=1)

        release.set()
        request_thread.join(3)
        shutdown_thread.join(3)
        self.assertFalse(request_thread.is_alive())
        self.assertFalse(shutdown_thread.is_alive())
        self.assertNotIn("error", response, response.get("error"))
        self.assertEqual(response.get("status"), 200)
        self.assertEqual(response.get("body"), b'{"finished": true}')
        self.assertEqual(shutdown_result, {"drained": True})
        self.assertEqual(server.active_requests, 0)
        self.assertEqual(hook_calls, [0])
        self.assertEqual(lifecycle.state, "STOPPED")

    def test_close_without_serve_loop_runs_shutdown_hook_once(self):
        calls = []
        server = create_server(shutdown_hook=lambda: calls.append("unloaded"))
        server.server_close()
        server.server_close()
        self.assertEqual(calls, ["unloaded"])


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(GracefulShutdownTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        return 1
    print("ATLAS-248 GRACEFUL SHUTDOWN PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
