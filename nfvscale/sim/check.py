"""Kiểm chứng simulator (lệnh check-sim). Bốn phần:

1. Ví dụ số trong kế hoạch (mục 5): công thức trong code phải cho đúng các con số anh tính tay được.
2. Lưới utilization: mô phỏng từng gói tin trên một instance ở utilization cố định, so p95 với công thức CT4.
3. Bước thật: lấy ngẫu nhiên các bước 10 phút của các institution trong scenario, đặt số instance theo CT2 với
   rho_SLA, cho tải dao động từng phút (CT8), mô phỏng từng gói rồi so p95 từng phút với công thức.
4. Simulator: chạy một ngày với policy ngẫu nhiên, kiểm tra tải đến = tải phục vụ + tải bỏ, cùng seed
   cho cùng kết quả, trễ tăng khi tải tăng.

Đạt khi: phần 1 và 4 đúng hết; ở phần 2 mọi điểm lệch dưới 10 %; ở phần 3 ít nhất 95 % số phút lệch dưới 10 %.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from nfvscale.paths import results_root
from nfvscale.profiles import LN20
from nfvscale.scenario import Scenario, instance_bounds, read_series, series_load
from nfvscale.sim import queueing as Q
from nfvscale.sim.engine import Simulator, summarize
from nfvscale.sim.packet import p95_by_segment

TOL = 0.10
MIN_SHARE = 0.95
MU_SIM_MAX = 3250.0   # mô phỏng gói với năng lực lớn hơn thì đổi thang thời gian (xem _packet_p95)
RHO_SKIP = 0.97       # phút có utilization cao hơn thì công thức gần vô cùng, không so


def plan_examples() -> list[dict]:
    """Các ví dụ của mục 5 trong kế hoạch (firewall t2.micro, mu = 13.000, 90.000 gói/giây)."""
    mu, lam = 13000.0, 90000.0
    sim = Simulator(_example_profile(), 600, c_min=1, c_max=40, seed=0)
    sim.reset(8, seed=0)
    r = sim.step(lam, target=9)
    day = Simulator(_example_profile(), 600, c_min=1, c_max=40, seed=0)
    day.reset(9, seed=0)
    hours = sum(day.step(lam, target=9).inst_hours for _ in range(144))
    ex = [
        ("CT1 λ = 54.000.000 ÷ 600", 90000.0, 54_000_000 / 600, "gói/s"),
        ("CT2 số instance cần (ρmax 0,8)", 9, int(Q.c_need(lam, mu, 0.8)), "instance"),
        ("CT3 utilization với 9 instance", 0.769, float(Q.utilization(lam, 9, mu)), ""),
        ("CT4 p95 với 9 instance", 1.0, float(Q.p95_s(lam, 9, mu)) * 1000, "ms"),
        ("CT4 p95 với 8 instance", 1.7, float(Q.p95_s(lam, 8, mu)) * 1000, "ms"),
        ("CT5 ρ_SLA với D = 1,5 ms", 0.846, Q.rho_sla(mu, 1.5), ""),
        ("CT6 packet loss với 6 instance", 0.133, float(Q.drop_fraction(lam, 6, mu)), ""),
        ("CT7 c hiệu dụng (8 + 1 mới, d = 2 phút)", 8.8, r.c_eff, "instance"),
        ("CT9 giữ 9 instance một ngày", 216.0, hours, "instance-hours"),
    ]
    out = []
    for name, want, got, unit in ex:
        ok = abs(got - want) <= 0.01 * abs(want) + 1e-9 or (unit == "ms" and abs(got - want) < 0.05)
        out.append({"check": name, "plan": want, "code": round(float(got), 4), "unit": unit, "ok": bool(ok)})
    return out


def _example_profile():
    from dataclasses import replace

    from nfvscale.profiles import StartupSpec, load_profile
    p = load_profile("fw_t2micro")
    return replace(p, base_latency_ms=0.0, drain_s=30.0, startup=StartupSpec(120.0, 120.0, "fixed"))


def _packet_p95(rates: np.ndarray, mu: float, rng, service: str = "exp", seg_s: float = 60.0):
    """p95 (giây) từng phút. Năng lực lớn thì co thang thời gian: M/M/1 với (lam, mu) có trễ bằng
    (mu'/mu) lần trễ của M/M/1 với (lam x mu'/mu, mu'), nên mô phỏng ít gói hơn mà kết quả như nhau."""
    k = min(1.0, MU_SIM_MAX / mu)
    p95, cnt = p95_by_segment(np.asarray(rates) * k, seg_s, mu * k, rng, service)
    return p95 * k, cnt


def grid(mu: float, rho_sla: float, seed: int, minutes: int = 10) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for rho in sorted({0.3, 0.5, 0.7, 0.8, round(rho_sla, 3), 0.9}):
        rates = np.full(minutes, rho * mu)
        f = float(Q.p95_s(rho * mu, 1, mu))
        pm, _ = _packet_p95(rates, mu, rng)
        pkt = float(np.nanmedian(pm))
        pd1, _ = _packet_p95(rates, mu, rng, service="det")
        rows.append({"rho": rho, "p95_formula_ms": f * 1000, "p95_packet_ms": pkt * 1000,
                     "err": abs(pkt - f) / f, "p95_md1_ms": float(np.nanmedian(pd1)) * 1000})
    return pd.DataFrame(rows)


def real_steps(scn: Scenario, n_steps: int, seed: int, intra) -> tuple[pd.DataFrame, dict]:
    p = scn.profile
    rng = np.random.default_rng(seed)
    df = read_series(scn.dataset, scn.train_series)
    if df.empty:
        raise FileNotFoundError("không có chuỗi nào của scenario trong bảng chuẩn")
    a, b = scn.split["train"]
    df = df[(df["t"] >= a) & (df["t"] < b)].dropna(subset=["load"])
    df = df[df["load"] > 0].reset_index(drop=True)
    picks = df.iloc[rng.choice(len(df), size=min(n_steps * 3, len(df)), replace=False)]
    rows, skipped, used = [], 0, 0
    for _, r in picks.iterrows():
        if used >= n_steps:
            break
        lam = float(r["load"])
        c = max(1, int(Q.c_need(lam, p.capacity, p.rho_sla)))
        g = intra.sample(rng)
        lam_i = lam * g / c  # tải mỗi instance từng phút
        rho_k = lam_i / p.capacity
        if rho_k.max() >= RHO_SKIP:
            skipped += 1
            continue
        used += 1
        f = Q.p95_s(lam_i, 1, p.capacity)
        pkt, cnt = _packet_p95(lam_i, p.capacity, rng)
        for k in range(len(g)):
            if np.isnan(pkt[k]):
                continue
            rows.append({"series_id": r["series_id"], "t": r["t"], "minute": k, "lam_step": lam, "c": c,
                         "rho": rho_k[k], "p95_formula_ms": f[k] * 1000, "p95_packet_ms": pkt[k] * 1000,
                         "err": abs(pkt[k] - f[k]) / f[k], "packets_sim": int(cnt[k])})
    return pd.DataFrame(rows), {"steps_used": used, "steps_skipped_rho_ge_0.97": skipped}


def engine_checks(scn: Scenario, lam_day: np.ndarray, c_max: int, intra, seed: int) -> list[dict]:
    p = scn.profile

    def run(s):
        sim = Simulator(p, scn.step_s, intra, c_min=scn.c_min, c_max=c_max, seed=s)
        rng = np.random.default_rng(1000 + s)
        sim.reset(int(Q.c_need(lam_day[0], p.capacity, p.rho_sla)), seed=s)
        res = []
        for lam in lam_day:
            want = int(Q.c_need(lam, p.capacity, p.rho_sla)) + int(rng.integers(-2, 3))
            res.append(sim.step(lam, target=want))
        return res

    r1, r2, r3 = run(seed), run(seed), run(seed + 1)
    arr = sum(r.arrived for r in r1)
    gap = abs(arr - sum(r.served + r.dropped for r in r1)) / max(arr, 1e-9)
    same = [x.as_dict() for x in r1] == [x.as_dict() for x in r2]
    differ = [x.as_dict() for x in r1] != [x.as_dict() for x in r3]
    lam_grid = np.linspace(0.1, 0.95, 18) * 10 * p.capacity
    mono = bool(np.all(np.diff(Q.p95_s(lam_grid, 10, p.capacity)) > 0))
    within = all(scn.c_min <= r.target <= c_max for r in r1)
    s = summarize(r1)
    return [
        {"check": "tải đến = tải phục vụ + tải bỏ", "value": f"lệch {gap:.1e}", "ok": gap < 1e-9},
        {"check": "cùng seed cho cùng kết quả", "value": str(same), "ok": same},
        {"check": "khác seed thì khác (có ngẫu nhiên thật)", "value": str(differ),
         "ok": differ or (p.startup.sigma == 0 and not intra.enabled)},
        {"check": "trễ tăng khi tải tăng", "value": str(mono), "ok": mono},
        {"check": "số instance luôn trong [c_min, c_max]", "value": f"[{scn.c_min}, {c_max}]", "ok": within},
        {"check": "một ngày policy ngẫu nhiên (tham khảo)",
         "value": f"V {s['violation_rate']:.3f}, packet loss {s['drop_rate']:.4f}, {s['inst_hours']:.1f} instance-hours",
         "ok": True},
    ]


def run(scn: Scenario, n_steps: int = 20, seed: int = 0, grid_minutes: int = 10) -> dict:
    p = scn.profile
    out_dir = results_root() / "check_sim" / scn.name
    out_dir.mkdir(parents=True, exist_ok=True)
    intra = scn.make_intrastep()
    report: dict = {"scenario": scn.name, "profile": p.name, "mu": p.capacity, "rho_sla": p.rho_sla,
                    "intrastep": intra.source, "intrastep_windows": 0 if intra.windows is None else len(intra.windows)}

    ex = plan_examples()
    report["examples"] = ex

    g = grid(p.capacity, p.rho_sla, seed, grid_minutes)
    g.to_csv(out_dir / "grid.csv", index=False)
    report["grid"] = g.to_dict("records")
    report["grid_ok"] = bool((g["err"] < TOL).all())

    try:
        st, info = real_steps(scn, n_steps, seed, intra)
        st.to_csv(out_dir / "real_steps.csv", index=False)
        share = float((st["err"] < TOL).mean()) if len(st) else float("nan")
        report["real"] = {**info, "minutes": len(st), "share_err_below_10pct": share,
                          "median_err": float(st["err"].median()) if len(st) else float("nan"),
                          "p95_err": float(st["err"].quantile(0.95)) if len(st) else float("nan")}
        report["real_ok"] = bool(len(st) > 0 and share >= MIN_SHARE)
        sid = scn.train_series[0]
        tr = series_load(scn, sid, "train")
        _, c_max = instance_bounds(scn, tr["load"])
        day = tr["load"].to_numpy()[: int(86400 // scn.step_s)]
    except FileNotFoundError as e:
        report["real"] = {"skipped": str(e)}
        report["real_ok"] = None
        n = int(86400 // scn.step_s)
        day = 10 * p.capacity * p.rho_sla * (0.6 + 0.4 * np.sin(np.linspace(0, 2 * math.pi, n)))
        c_max = 20

    eng = engine_checks(scn, day, c_max, intra, seed)
    report["engine"] = eng
    report["passed"] = bool(all(e["ok"] for e in ex) and report["grid_ok"] and report["real_ok"] is not False
                            and all(e["ok"] for e in eng))
    (out_dir / "check_sim.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str),
                                            encoding="utf-8")
    report["out_dir"] = str(out_dir)
    return report


__all__ = ["run", "plan_examples", "grid", "LN20"]
