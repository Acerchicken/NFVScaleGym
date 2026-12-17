"""Hiệu chuẩn tự động 1 container Firewall 0.25 vCPU để đo năng lực thật (mu_real) trên máy chạy demo.

Nhờ hệ số quy đổi K = mu_real / 3250, số container thật cần trên máy demo khớp 1-1 với
số container mà model TFT / PPO / HPA của NFVScaleGym tính ra cho tải CESNET.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from demo_live.docker_ctrl import DEMO_DIR, DockerFirewallController

CALIB_FILE = DEMO_DIR / "calibration.json"
PROFILE_MU = 3250.0   # mu của fw_cnf_quarter (pps)

# Giá trị mặc định an toàn nếu chưa chạy calibrate (có thể chạy `python -m demo_live calibrate` để đo chính xác)
DEFAULT_CALIB = {
    "l4": {"mu_real": 850.0, "scale_k": 850.0 / PROFILE_MU, "sla_ms": 6.0, "calibrated": False},
    "l7": {"mu_real": 320.0, "scale_k": 320.0 / PROFILE_MU, "sla_ms": 6.0, "calibrated": False},
}


def load_calibration(mode: str) -> dict:
    if CALIB_FILE.exists():
        try:
            data = json.loads(CALIB_FILE.read_text(encoding="utf-8"))
            if mode in data:
                return data[mode]
        except Exception:
            pass
    return dict(DEFAULT_CALIB[mode])


def save_calibration(mode: str, entry: dict) -> None:
    data = {}
    if CALIB_FILE.exists():
        try:
            data = json.loads(CALIB_FILE.read_text(encoding="utf-8"))
        except Exception:
            data = {}
    data[mode] = entry
    CALIB_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def run_calibration(
    ctrl: DockerFirewallController,
    mode: str = "l4",
    sla_ms: float = 6.0,
    verbose: bool = True,
) -> dict:
    """Quét tải tăng dần vào đúng 1 container Firewall 0.25 vCPU để tìm điểm bão hòa mu_real."""
    ctrl.ensure_infra()
    ctrl.set_mode(mode)
    ctrl.cleanup_firewalls()
    ctrl.scale_to(1, wait_ready=True)
    time.sleep(0.5)

    # Thang quét tải phù hợp từng mode
    rates = [150, 300, 500, 750, 1000, 1400, 1800, 2400, 3200] if mode == "l4" \
        else [60, 120, 200, 300, 450, 650, 900, 1200]
    unit = "pps" if mode == "l4" else "rps"

    if verbose:
        print(f"\n=== Hiệu chuẩn 1 container Firewall 0.25 vCPU (mode={mode.upper()}, SLA p95 <= {sla_ms} ms) ===")
        print(f"{'Tải (' + unit + ')':>12} | {'CPU quota %':>11} | {'p50 (ms)':>9} | {'p95 (ms)':>9} | {'Drop %':>7} | Trạng thái")
        print("-" * 74)

    rows = []
    mu_real = None
    last_good = rates[0]

    for r in rates:
        res = ctrl.run_traffic_step([r, r], slice_s=1.0, sla_ms=sla_ms, max_drop=0.005, timeout_ms=250)
        cpu = float(res["cpu_util"])
        p50 = float(res["p50_ms"])
        p95 = float(res["p95_ms"])
        drop = float(res["drop_rate"])
        overloaded = (p95 > sla_ms) or (drop > 0.005) or (cpu >= 0.90)

        row = {
            "rate": r,
            "cpu_util": round(cpu, 3),
            "p50_ms": p50,
            "p95_ms": p95,
            "drop_rate": round(drop, 4),
            "overloaded": overloaded,
        }
        rows.append(row)
        if verbose:
            tag = "QUÁ TẢI" if overloaded else "OK"
            print(f"{r:12.0f} | {cpu * 100:10.1f}% | {p50:9.2f} | {p95:9.2f} | {drop * 100:6.2f}% | {tag}")

        if not overloaded:
            last_good = r
        else:
            # Điểm ngưỡng SLA tương ứng ~rho_SLA (0.84) của năng lực tối đa mu_real
            if mu_real is None:
                # Nội suy điểm đạt ~84% năng lực
                if cpu > 0.25:
                    est_from_cpu = r / min(cpu, 1.05)
                    mu_real = 0.5 * (last_good / 0.84) + 0.5 * est_from_cpu
                else:
                    mu_real = (0.5 * (last_good + r)) / 0.84
            # Chạy thêm tối đa 1 mức quá tải để thấy rõ đường cong rồi dừng
            if p95 > sla_ms * 2.5 or drop > 0.05:
                break

    if mu_real is None:
        # Máy quá khỏe, chưa bão hòa hết thang -> ước lượng từ điểm cuối theo CPU
        last = rows[-1]
        mu_real = (last["rate"] / max(0.35, last["cpu_util"])) if last["cpu_util"] > 0.2 else rates[-1] * 1.15

    mu_real = round(float(mu_real), 1)
    scale_k = round(mu_real / PROFILE_MU, 5)
    entry = {
        "mode": mode,
        "unit": unit,
        "mu_real": mu_real,
        "profile_mu": PROFILE_MU,
        "scale_k": scale_k,
        "sla_ms": sla_ms,
        "fw_rules": ctrl.fw_rules,
        "calibrated": True,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "sweep": rows,
    }
    save_calibration(mode, entry)

    if verbose:
        print("-" * 74)
        print(f"=> Kết quả: mu_real = {mu_real} {unit}/container (0.25 vCPU) | hệ số quy đổi K = {scale_k}")
        print(f"=> Đã lưu vào {CALIB_FILE}\n")

    return entry
