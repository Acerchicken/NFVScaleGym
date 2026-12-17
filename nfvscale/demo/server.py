"""Web server của demo. Chỉ nghe ở 127.0.0.1 (máy khác không vào được), chỉ dùng thư viện chuẩn của Python.

  GET  /            trang demo
  GET  /api/info    thông số phiên và các bước đã chạy
  POST /api/step    {"mult": 1.5}: chạy bước kế tiếp với tải x 1,5
  POST /api/reset   chạy lại từ đầu
  POST /api/config  {"series": "inst_0080", "day": "2024-07-05", "policies": ["hpa", "ppo:fcast:tft_q@margin"]}.
                    Đổi institution hoặc ngày thì chạy lại từ đầu; chỉ đổi phương pháp thì giữ thời điểm đang xem
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from nfvscale.demo.session import DemoSession

PAGE = Path(__file__).with_name("index.html")


def make_server(session: DemoSession, port: int) -> ThreadingHTTPServer:
    lock = threading.Lock()   # phiên demo không chạy song song được
    page = PAGE.read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, body: bytes, kind: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, status: int = 200) -> None:
            self._send(json.dumps(obj).encode("utf-8"), "application/json", status)

        def do_GET(self):
            if self.path == "/":
                self._send(page, "text/html")
            elif self.path == "/api/info":
                with lock:
                    self._json(session.info())
            else:
                self._json({"error": "không có trang này"}, 404)

        def do_POST(self):
            try:
                data = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                mult = float(data.get("mult", 1.0))
            except (ValueError, AttributeError, TypeError):
                return self._json({"error": "dữ liệu gửi lên không hợp lệ"}, 400)
            with lock:
                if self.path == "/api/step":
                    if session.done:
                        return self._json({"error": "đã hết ngày"}, 409)
                    self._json(session.step(mult))
                elif self.path == "/api/reset":
                    session.reset()
                    self._json(session.info())
                elif self.path == "/api/config":
                    try:
                        session.configure(str(data.get("series")), tuple(data.get("policies") or ()), data.get("day"))
                    except (ValueError, KeyError, TypeError) as e:
                        return self._json({"error": str(e)}, 400)
                    self._json(session.info())
                else:
                    self._json({"error": "không có lệnh này"}, 404)

        def log_message(self, *args):   # không in từng request ra màn hình
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)
