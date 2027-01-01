"""Harta live în browser: un server mic, doar pe acest calculator (127.0.0.1), fără nimic de instalat.

Pagina (`assets/web/index.html`) cere starea de câteva ori pe secundă și primește doar punctele și mesajele noi. Comenzile
(butoane sau voce) vin prin POST și sunt citite de misiune cu `take()`; serverul nu atinge niciodată simularea.
"""
from __future__ import annotations

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

PAGE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "assets", "web", "index.html"))
PORT, TRIES = 8765, 10
CELL = 0.06  # [m] un singur punct într-un cub de atât
CHUNK, LIMIT = 6000, 150_000  # puncte trimise odată; puncte în total


class WebMap:
    def __init__(self, port: int = PORT):
        self.lock = threading.Lock()
        self.points: list[int] = []  # x, y, z în cm și felul (0 robot, 1 dronă), unul după altul
        self.seen: set[int] = set()
        self.log: list[dict] = []
        self.state: dict = {}
        self.orders: list[dict] = []
        with open(PAGE, "rb") as f:
            self.page = f.read()
        web = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _local(self) -> bool:
                """Doar pagina proprie: un alt site deschis în browser nu poate citi starea sau comanda robotul."""
                host = self.headers.get("Host", "")
                ok = host in (f"127.0.0.1:{web.port}", f"localhost:{web.port}")
                return ok and self.headers.get("Origin", f"http://{host}") == f"http://{host}"

            def _send(self, code: int, body: bytes, kind: str = "application/json"):
                self.send_response(code)
                self.send_header("Content-Type", kind + "; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):  # noqa: N802
                path, _, query = self.path.partition("?")
                if not self._local():
                    self._send(403, b"{}")
                elif path == "/":
                    self._send(200, web.page, "text/html")
                elif path == "/stare":
                    q = dict(p.split("=", 1) for p in query.split("&") if "=" in p)
                    self._send(200, web.since(int(q.get("p", 0) or 0), int(q.get("l", 0) or 0)))
                else:
                    self._send(404, b"{}")

            def do_POST(self):  # noqa: N802
                n = int(self.headers.get("Content-Length", 0) or 0)
                body = self.rfile.read(min(n, 2000))
                try:
                    order = json.loads(body)
                    assert self._local() and self.path == "/comanda" and isinstance(order, dict)
                except (ValueError, AssertionError):
                    self._send(403, b"{}")
                    return
                with web.lock:
                    web.orders = [*web.orders[-9:], {k: str(order[k])[:200] for k in ("buton", "text") if k in order}]
                self._send(200, b"{}")

        for p in range(port, port + TRIES):
            try:
                self.server = ThreadingHTTPServer(("127.0.0.1", p), Handler)
                break
            except OSError:
                continue
        else:
            raise OSError(f"porturile {port}–{port + TRIES - 1} sunt ocupate")
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}/"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    # --- din misiune
    def add(self, points, kind: int = 0):
        p = np.asarray(points, float).reshape(-1, 3)
        if not len(p) or len(self.points) // 4 >= LIMIT:
            return
        key = np.floor(p / CELL).astype(np.int64) + 4096
        key = key[:, 0] << 26 | key[:, 1] << 13 | key[:, 2]
        _, first = np.unique(key, return_index=True)
        cm, new = np.round(p * 100).astype(int), []
        for i in first:
            k = int(key[i])
            if k not in self.seen:
                self.seen.add(k)
                new += [int(cm[i, 0]), int(cm[i, 1]), int(cm[i, 2]), kind]
        with self.lock:
            self.points += new

    def tell(self, t: float, text: str):
        with self.lock:
            self.log.append({"t": round(t, 1), "m": text})

    def set(self, **values):
        with self.lock:
            self.state.update(values)

    def take(self) -> list[dict]:
        with self.lock:
            out, self.orders = self.orders, []
        return out

    def since(self, p: int, n: int) -> bytes:
        with self.lock:
            p = max(p, 0) * 4 if p * 4 <= len(self.points) else 0
            n = max(n, 0) if n <= len(self.log) else 0
            new = self.points[p:p + CHUNK * 4]
            data = {"de_la": p // 4, "puncte": new, "total": len(self.points) // 4, "jurnal_de_la": n, "jurnal": self.log[n:],
                    "stare": self.state}
            return json.dumps(data, ensure_ascii=False, default=float).encode()

    def close(self):
        self.server.shutdown()
        self.server.server_close()
