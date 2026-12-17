"""CLI cho demo_live: chạy demo firewall thật (Docker, tối đa 2 làn song song) kết nối với NFVScaleGym.

Ví dụ:
    python -m demo_live build
    python -m demo_live calibrate --mode both
    python -m demo_live run
    python -m demo_live down
"""
from __future__ import annotations

import argparse
import sys
import webbrowser

from demo_live.calibrate import run_calibration
from demo_live.docker_ctrl import DockerFirewallController


def cmd_build(_args) -> int:
    ctrl = DockerFirewallController()
    print("Đang build các Docker image (backend, lb dual-lane, gen dual-lane, firewall L4/L7)...")
    ctrl.build_images()
    print("Build hoàn tất!")
    return 0


def cmd_calibrate(args) -> int:
    modes = ["l4", "l7"] if args.mode == "both" else [args.mode]
    ctrl = DockerFirewallController(mode=modes[0], fw_rules=args.fw_rules)
    try:
        for m in modes:
            run_calibration(ctrl, mode=m, sla_ms=6.0, verbose=True)
    finally:
        ctrl.cleanup_firewalls()
    return 0


def cmd_attack(args) -> int:
    ctrl = DockerFirewallController(mode=args.mode)
    ctrl.ensure_infra()
    if ctrl.ready_count(0) == 0:
        print("Đang bật 1 container firewall để kiểm chứng...")
        ctrl.scale_to(1, wait_ready=True, lane=0)
    res = ctrl.run_attack_probe(count=args.count, lane=0)
    print(f"\n[Kiểm chứng Firewall mode={res['mode'].upper()}]")
    print(f"  Gói tấn công bị chặn : {res['blocked']}/{res['attack_sent']}")
    print(f"  Gói hợp lệ cho qua   : {res['clean_passed']}/{res['clean_sent']}")
    for s in res.get("samples", []):
        print("  Mẫu:", s)
    return 0


def cmd_down(_args) -> int:
    ctrl = DockerFirewallController()
    print("Đang dừng và dọn toàn bộ container của demo_live...")
    ctrl.down_all()
    print("Đã dọn sạch!")
    return 0


def cmd_run(args) -> int:
    from demo_live.server import make_server
    from demo_live.session import LiveDemoSession

    policies = tuple(args.policies) if args.policies else ((args.policy,) if args.policy else None)
    print(f"Đang khởi động hạ tầng Docker + nạp model TFT (mode={args.mode}, series={args.series}, policies={policies or 'mặc định 2 làn'})...")
    session = LiveDemoSession(
        scenario_name=args.scenario,
        series_id=args.series,
        day=args.day,
        policies=policies,
        mode=args.mode,
        start_hour=args.start,
        step_real_s=args.step_s,
        fw_rules=args.fw_rules,
        max_containers=args.max_containers,
    )
    if args.calibrate:
        session.calibrate()

    server = make_server(session, args.port)
    url = f"http://127.0.0.1:{args.port}"
    print(f"\nDemo Firewall thật ({len(session.policies)} làn song song) đang chạy tại: {url}")
    print("Mở thêm 1 cửa sổ terminal chạy:  docker ps --filter label=nfvscale.live=true")
    print("Bấm Ctrl+C để dừng và dọn container firewall.\n", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nĐang dừng server và dọn container firewall...")
    finally:
        server.server_close()
        if not args.keep_containers:
            session.ctrl.cleanup_firewalls()
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m demo_live", description="Demo co giãn VNF Firewall thật trên Docker")
    sub = p.add_subparsers(dest="cmd")

    sub.add_parser("build", help="build toàn bộ Docker image").set_defaults(func=cmd_build)

    cal = sub.add_parser("calibrate", help="hiệu chuẩn 1 container firewall 0.25 vCPU để đo mu_real")
    cal.add_argument("--mode", choices=("l4", "l7", "both"), default="l4")
    cal.add_argument("--fw-rules", type=int, default=20000, help="số luật ACL L4 mỗi container; nhiều luật thì mỗi gói tốn CPU hơn")
    cal.set_defaults(func=cmd_calibrate)

    atk = sub.add_parser("attack", help="gửi gói tấn công kiểm chứng firewall chặn thật")
    atk.add_argument("--mode", choices=("l4", "l7"), default="l4")
    atk.add_argument("--count", type=int, default=20)
    atk.set_defaults(func=cmd_attack)

    sub.add_parser("down", help="dừng và xóa toàn bộ container của demo_live").set_defaults(func=cmd_down)

    run = sub.add_parser("run", help="chạy dashboard demo firewall thật (mặc định)")
    run.add_argument("--scenario", default="A_fw_cesnet")
    run.add_argument("--series", default="inst_0048", help="institution ban đầu (mặc định inst_0048, đổi được trên màn hình)")
    run.add_argument("--day", default="2024-07-05", help="ngày tập test (mặc định 2024-07-05, đổi được trên màn hình)")
    run.add_argument("--policies", nargs="+", default=None, metavar="POLICY",
                     help="1 hoặc 2 phương pháp chạy song song thật, mặc định: hpa ppo_lag:fcast:tft_q@margin")
    run.add_argument("--policy", default=None, help="(tương thích cũ) chỉ định 1 phương pháp")
    run.add_argument("--mode", choices=("l4", "l7"), default="l4", help="l4 (nftables/iptables) hoặc l7 (NGINX WAF)")
    run.add_argument("--start", type=int, default=6, choices=range(0, 24), help="giờ bắt đầu UTC")
    run.add_argument("--step-s", type=float, default=6.0, help="số giây thật cho mỗi bước 10 phút (chia thành 10 lát đo)")
    run.add_argument("--fw-rules", type=int, default=None, help="số luật ACL L4 mỗi container (mặc định: như lần hiệu chuẩn gần nhất)")
    run.add_argument("--max-containers", type=int, default=16, help="giới hạn container tối đa cho mỗi làn")
    run.add_argument("--port", type=int, default=8055)
    run.add_argument("--calibrate", action="store_true", help="chạy hiệu chuẩn tự động trước khi mở web")
    run.add_argument("--no-browser", action="store_true")
    run.add_argument("--keep-containers", action="store_true")
    run.set_defaults(func=cmd_run)

    raw = sys.argv[1:] if argv is None else argv
    if not raw or raw[0].startswith("-"):
        raw = ["run", *raw]
    args = p.parse_args(raw)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
