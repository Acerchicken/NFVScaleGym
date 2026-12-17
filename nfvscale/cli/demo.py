"""Lệnh demo: màn hình demo tải vào, dự báo, hàng đợi và co giãn."""
from __future__ import annotations


def cmd_demo(args) -> int:
    import webbrowser

    from nfvscale.demo.server import make_server
    from nfvscale.demo.session import DemoSession
    from nfvscale.scenario import load_scenario

    print("Đang nạp dữ liệu và model dự báo (khoảng 10 giây)...")
    session = DemoSession(load_scenario(args.scenario), args.series, args.day, tuple(args.policies), args.start)
    server = make_server(session, args.port)
    url = f"http://localhost:{args.port}"
    print(f"Demo chạy ở {url}  (bấm Ctrl+C để dừng)", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Đã dừng demo.")
    finally:
        server.server_close()
    return 0


def register(sub) -> None:
    d = sub.add_parser("demo", help="mở màn hình demo: tải vào, TFT dự báo, hàng đợi, instance thêm bớt")
    d.add_argument("--scenario", default="A_fw_cesnet")
    d.add_argument("--series", default="inst_0048", help="institution ban đầu, đổi được trên màn hình")
    d.add_argument("--day", default="2024-06-12", help="ngày ban đầu, ví dụ 2024-06-12, đổi được trên màn hình")
    d.add_argument("--policies", nargs="+", default=["hpa", "ppo_lag:fcast:tft_q@margin"], metavar="POLICY",
                   help="các phương pháp ban đầu (1 đến 6), đổi được trên màn hình")
    d.add_argument("--start", type=int, default=6, choices=range(0, 24), metavar="GIỜ", help="giờ bắt đầu (UTC)")
    d.add_argument("--port", type=int, default=8050)
    d.add_argument("--no-browser", action="store_true", help="không tự mở trình duyệt")
    d.set_defaults(func=cmd_demo)
