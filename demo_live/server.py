"""Web server cho demo chạy thật (127.0.0.1:8055), chỉ dùng thư viện chuẩn của Python.

  GET  /                  trang dashboard trực quan (tối đa 2 cụm Docker Firewall chạy song song)
  GET  /api/info          trạng thái phiên, lịch sử bước thật (kèm 10 phút con đo thật), cấu hình, lượt so sánh
  GET  /api/containers    đọc lại docker stats & kernel counters trực tiếp cho tất cả các làn
  POST /api/step          {"mult": 1.5}: chạy 1 bước bơm tải thật & scale container thật song song
  POST /api/reset         dọn container và chạy lại từ giờ bắt đầu
  POST /api/config        đổi mode (l4/l7), institution, day, policies (1..2 làn)
  POST /api/calibrate     hiệu chuẩn 1 container 0.25 vCPU
  POST /api/attack        bắn gói tin / request tấn công để kiểm chứng firewall chặn thật
  POST /api/delete_saved  xóa 1 lượt lưu so sánh
  POST /api/clear_saved   xóa toàn bộ lượt lưu so sánh
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from demo_live.session import LiveDemoSession

PAGE = Path(__file__).with_name("index.html")


def make_server(session: LiveDemoSession, port: int = 8055) -> ThreadingHTTPServer:
    lock = threading.Lock()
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
            self._send(json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json", status)

        def do_GET(self):
            if self.path == "/":
                self._send(page, "text/html")
            elif self.path == "/api/info":
                with lock:
                    self._json(session.info())
            elif self.path == "/api/containers":
                try:
                    snap = session.ctrl.poll_metrics_all()
                    n = len(session.policies)
                    self._json({
                        "containers_by_lane": [snap.get(i, []) for i in range(n)],
                        "mode": session.ctrl.mode,
                    })
                except Exception as e:
                    self._json({"error": str(e)}, 500)
            else:
                self._json({"error": "Không có đường dẫn này"}, 404)

        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length") or 0)
                data = json.loads(self.rfile.read(length) or b"{}") if length else {}
            except (ValueError, TypeError):
                return self._json({"error": "Dữ liệu JSON không hợp lệ"}, 400)

            with lock:
                try:
                    if self.path == "/api/step":
                        if session.done:
                            return self._json({"error": "Đã hết ngày trong dữ liệu"}, 409)
                        mult = float(data.get("mult", 1.0))
                        self._json(session.step(mult))
                    elif self.path == "/api/reset":
                        session.reset()
                        self._json(session.info())
                    elif self.path == "/api/config":
                        policies = data.get("policies")
                        if policies is None and data.get("policy"):
                            policies = [data["policy"]]
                        session.configure(
                            series_id=data.get("series"),
                            policies=policies,
                            mode=data.get("mode"),
                            day=data.get("day"),
                            start_hour=data.get("start_hour"),
                            step_real_s=data.get("step_real_s"),
                            save_current=bool(data.get("save_current", True)),
                        )
                        self._json(session.info())
                    elif self.path == "/api/calibrate":
                        cal = session.calibrate()
                        self._json({"calib": cal, "info": session.info()})
                    elif self.path == "/api/attack":
                        cnt = int(data.get("count", 20))
                        lane = data.get("lane")
                        self._json(session.attack_probe(cnt, lane=int(lane) if lane is not None else None))
                    elif self.path == "/api/delete_saved":
                        session.delete_saved_run(str(data.get("key", "")))
                        self._json(session.info())
                    elif self.path == "/api/clear_saved":
                        session.clear_saved_runs()
                        self._json(session.info())
                    else:
                        self._json({"error": "Không có lệnh này"}, 404)
                except (ValueError, KeyError, RuntimeError) as e:
                    self._json({"error": str(e)}, 400)
                except Exception as e:
                    self._json({"error": f"Lỗi hệ thống: {e}"}, 500)

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)
