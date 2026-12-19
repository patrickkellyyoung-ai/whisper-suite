"""WHISP-590: Built-in `std.port_forward` local TCP proxy helper for dev workflows."""

from __future__ import annotations

import socket
import threading


def _pipe(src: socket.socket, dst: socket.socket) -> None:
    try:
        while True:
            data = src.recv(4096)
            if not data:
                break
            dst.sendall(data)
    except OSError:
        pass
    finally:
        src.close()
        dst.close()


class TcpPortForwarder:
    """Forwards local TCP connections from listen_port to target_host:target_port."""

    def __init__(self, target_host: str, target_port: int, listen_port: int = 0) -> None:
        self.target_host = target_host
        self.target_port = target_port
        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.bind(("127.0.0.1", listen_port))
        self._srv.listen(16)
        self.listen_port = int(self._srv.getsockname()[1])
        self._running = False
        self._thread: threading.Thread | None = None

    def start(self) -> int:
        self._running = True
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._thread.start()
        return self.listen_port

    def _accept_loop(self) -> None:
        while self._running:
            try:
                client, _ = self._srv.accept()
            except OSError:
                break
            upstream = socket.create_connection((self.target_host, self.target_port), timeout=5)
            threading.Thread(target=_pipe, args=(client, upstream), daemon=True).start()
            threading.Thread(target=_pipe, args=(upstream, client), daemon=True).start()

    def stop(self) -> None:
        self._running = False
        self._srv.close()
