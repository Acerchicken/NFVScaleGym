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
RHO_SLA = 0.845       # rho_SLA của profile: tải tối đa đạt SLA / mu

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
    """Tìm tải lớn nhất 1 container chịu được mà còn đạt SLA, rồi đổi ra mu_real.

    Simulator định nghĩa tải đạt SLA tối đa = rho_SLA x mu, nên mu_real = tải_SLA / rho_SLA. Nhờ vậy khi policy bật
    thiếu container so với `c_need` thì cụm thật cũng vượt SLA, giống trong simulator.
    """
    ctrl.ensure_infra()
    ctrl.set_mode(mode)
    ctrl.cleanup_firewalls()
    ctrl.scale_to(1, wait_ready=True)
    unit = "pps" if mode == "l4" else "rps"
    max_drop = 0.001
    rows: list[dict] = []

    if verbose:
        print(f"\n=== Hiệu chuẩn 1 container Firewall 0.25 vCPU (mode={mode.upper()}, SLA p95 <= {sla_ms} ms) ===")
        print(f"{'Tải (' + unit + ')':>12} | {'CPU quota %':>11} | {'p50 (ms)':>9} | {'p95 (ms)':>9} | {'Drop %':>7} | Trạng thái")
        print("-" * 74)

    def passes(rate: float) -> bool:
        # Đo lại 1 lần nếu trượt: một nhịp khựng của máy có thể làm hỏng 1 lượt đo, hai lượt liền thì không.
        for _ in range(2):
            res = ctrl.run_traffic_step([rate] * 5, slice_s=0.6, sla_ms=sla_ms, max_drop=max_drop)
            p95, drop, cpu = float(res["p95_ms"]), float(res["drop_rate"]), float(res["cpu_util"])
            ok = p95 <= sla_ms and drop <= max_drop
            rows.append({
                "rate": round(rate), "cpu_util": round(cpu, 3), "p50_ms": float(res["p50_ms"]),
                "p95_ms": p95, "drop_rate": round(drop, 4), "overloaded": not ok,
            })
            if verbose:
                print(f"{rate:12.0f} | {cpu * 100:10.1f}% | {res['p50_ms']:9.2f} | {p95:9.2f} | {drop * 100:6.2f}% | "
                      f"{'Đạt SLA' if ok else 'VƯỢT SLA'}")
            if ok:
                return True
        return False

    ctrl.run_traffic_step([100.0] * 3, slice_s=0.4, sla_ms=sla_ms)      # làm nóng container, không ghi nhận
    good, bad = None, None
    rate = 100.0
    while bad is None and rate <= 20000:
        if passes(rate):
            good, rate = rate, rate * 1.5
        else:
            bad = rate
    if good is None:
        raise RuntimeError(f"1 container không đạt SLA ngay ở {rate:.0f} {unit}; máy đang quá bận, hãy hiệu chuẩn lại")
    if bad is not None:
        for _ in range(4):
            mid = (good * bad) ** 0.5
            if passes(mid):
                good = mid
            else:
                bad = mid

    mu_real = round(good / RHO_SLA, 1)
    entry = {
        "mode": mode,
        "unit": unit,
        "mu_real": mu_real,
        "sla_rate": round(good, 1),
        "profile_mu": PROFILE_MU,
        "scale_k": round(mu_real / PROFILE_MU, 5),
        "sla_ms": sla_ms,
        "fw_rules": ctrl.fw_rules,
        "calibrated": True,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "sweep": rows,
    }
    save_calibration(mode, entry)

    if verbose:
        print("-" * 74)
        print(f"=> Tải tối đa đạt SLA: {good:.0f} {unit}/container, mu_real = {mu_real} {unit} | hệ số quy đổi K = {entry['scale_k']}")
        print(f"=> Đã lưu vào {CALIB_FILE}\n")

    return entry
