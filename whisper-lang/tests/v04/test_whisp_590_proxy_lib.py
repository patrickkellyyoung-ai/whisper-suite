import socket
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.proxy_lib import TcpPortForwarder


def test_tcp_port_forwarder():
    echo_srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    echo_srv.bind(("127.0.0.1", 0))
    echo_srv.listen(4)
    echo_port = echo_srv.getsockname()[1]

    def _echo_once():
        conn, _ = echo_srv.accept()
        data = conn.recv(1024)
        conn.sendall(data)
        conn.close()

    t = threading.Thread(target=_echo_once, daemon=True)
    t.start()

    fwd = TcpPortForwarder("127.0.0.1", echo_port)
    fwd_port = fwd.start()
    try:
        with socket.create_connection(("127.0.0.1", fwd_port), timeout=3) as cli:
            cli.sendall(b"ping")
            assert cli.recv(1024) == b"ping"
    finally:
        fwd.stop()
        echo_srv.close()


if __name__ == "__main__":
    test_tcp_port_forwarder()
    print("WHISP-590_PASS")
