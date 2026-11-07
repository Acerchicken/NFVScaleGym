"""Bước 3: simulator khớp các ví dụ số trong kế hoạch, bảo toàn tải, tất định theo seed, khớp mô phỏng từng gói."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from nfvscale.cli import main
from nfvscale.profiles import StartupSpec, load_profile
from nfvscale.sim import IntraStep, Simulator, summarize
from nfvscale.sim import queueing as Q
from nfvscale.sim.check import plan_examples
from nfvscale.sim.packet import p95_by_segment
from nfvscale.sim.startup import StartupSampler

MU = 13000.0
REPO = Path(__file__).resolve().parent.parent


def fixed(profile="fw_t2micro", d=120.0, **kw):
    return replace(load_profile(profile), startup=StartupSpec(d, d, "fixed"), base_latency_ms=0.0, **kw)


# ---------------- công thức (mục 5 của kế hoạch)
def test_plan_examples():
    bad = [e for e in plan_examples() if not e["ok"]]
    assert not bad, bad


def test_formulas_directly():
    assert Q.c_need(90000, MU, 0.8) == 9
    assert Q.c_need(10400, MU, 0.8) == 1          # đúng bằng năng lực thì không làm tròn lên thêm
    assert abs(Q.utilization(90000, 9, MU) - 0.769) < 1e-3
    assert abs(Q.p95_s(90000, 9, MU) * 1000 - 0.9986) < 1e-3
    assert np.isinf(Q.p95_s(130000, 10, MU))       # rho = 1: vô cùng
    assert abs(Q.rho_sla(MU, 1.5) - 0.8464) < 1e-3
    assert abs(Q.drop_fraction(90000, 6, MU) - 0.1333) < 1e-3
    assert Q.drop_fraction(0, 0, MU) == 0


# ---------------- khởi động (CT7)
def test_startup_c_eff_and_carry_over():
    sim = Simulator(fixed(d=120), 600, c_max=40)
    sim.reset(8, seed=0)
    r = sim.step(90000, target=9)
    assert r.c_eff == pytest.approx(8.8) and r.c_ready == 8 and r.c_starting == 1
    assert sim.ready == 9 and len(sim.pending) == 0

    slow = Simulator(fixed(d=720), 600, c_max=40)
    slow.reset(8, seed=0)
    assert slow.step(90000, target=9).c_eff == pytest.approx(8.0)
    r2 = slow.step(90000, target=9)
    assert r2.c_eff == pytest.approx(8.8) and r2.c_starting == 1


def test_lognormal_startup_quantiles():
    spec = load_profile("fw_cnf_quarter").startup
    d = StartupSampler(spec, np.random.default_rng(0)).sample(200_000)
    assert np.median(d) == pytest.approx(30, rel=0.02)
    assert np.percentile(d, 90) == pytest.approx(60, rel=0.03)


def test_scale_down_cancels_pending_first_and_bills_drain():
    sim = Simulator(fixed(d=900), 600, c_max=40)
    sim.reset(5, seed=0)
    sim.step(30000, target=7)                       # 2 cái đang khởi động
    r = sim.step(30000, target=4)                   # bớt 3: hủy 2 đang khởi động, bớt 1 đang chạy
    assert r.removed == 1 and r.target == 4 and sim.ready == 4 and len(sim.pending) == 0
    assert r.inst_hours == pytest.approx((4 * 600 + 30) / 3600)


def test_billing_day_and_clipping():
    sim = Simulator(fixed(), 600, c_min=2, c_max=10)
    sim.reset(9, seed=0)
    res = [sim.step(90000, target=9) for _ in range(144)]
    assert sum(r.inst_hours for r in res) == pytest.approx(216.0)
    assert sim.step(1, target=0).target == 2 and sim.step(1, target=99).target == 10
    assert sim.step(1, delta=-50).target == 2


# ---------------- packet loss, bảo toàn, tất định
def test_drop_and_violation_when_overloaded():
    sim = Simulator(fixed(), 600, c_max=40)
    sim.reset(6, seed=0)
    r = sim.step(90000, target=6)
    assert r.drop == pytest.approx(12000 / 90000) and r.V == 1.0 and np.isinf(r.p95_ms)
    assert r.arrived == pytest.approx(r.served + r.dropped)


def test_latency_increases_with_load():
    p95 = []
    for lam in [20000, 60000, 90000, 100000]:
        sim = Simulator(fixed(), 600)
        sim.reset(9, seed=0)
        p95.append(sim.step(lam, target=9).p95_ms)
    assert all(np.diff(p95) > 0)


def _random_day(seed, intra):
    p = load_profile("fw_cnf_quarter")
    sim = Simulator(p, 600, intra, c_min=1, c_max=30, seed=seed)
    sim.reset(10, seed=seed)
    rng = np.random.default_rng(99)
    lam = 3250 * 10 * (0.6 + 0.4 * np.sin(np.linspace(0, 6.28, 144)))
    return [sim.step(x, target=int(rng.integers(5, 16))) for x in lam]


def test_conservation_and_determinism():
    intra = IntraStep(np.abs(np.random.default_rng(0).normal(1, 0.2, (50, 10))), 10)
    intra.windows /= intra.windows.mean(axis=1, keepdims=True)
    a, b, c = _random_day(1, intra), _random_day(1, intra), _random_day(2, intra)
    for r in a:
        assert r.arrived == pytest.approx(r.served + r.dropped, rel=1e-12)
    assert [r.as_dict() for r in a] == [r.as_dict() for r in b]
    assert [r.as_dict() for r in a] != [r.as_dict() for r in c]
    s = summarize(a)
    assert 0 <= s["violation_rate"] <= 1 and s["steps"] == 144 and s["inst_hours"] > 0


def test_flat_intrastep_matches_steady_state_formula():
    sim = Simulator(fixed(), 600)
    sim.reset(9, seed=0)
    r = sim.step(90000, target=9)
    assert r.p95_ms == pytest.approx(Q.p95_s(90000, 9, MU) * 1000) and r.V == 0.0


def test_intrastep_peak_minute_causes_violation():
    g = np.array([0.95, 1.0, 0.98, 1.1, 1.2, 1.05, 0.97, 0.92, 0.9, 0.93])  # ví dụ CT8
    intra = IntraStep(g[None, :] / g.mean(), 10)
    sim = Simulator(fixed(), 600, intra)
    sim.reset(9, seed=0)
    r = sim.step(9 * MU * 0.84, target=9)           # trung bình ngay dưới rho_SLA, phút đỉnh vượt
    assert 0 < r.V < 1 and r.rho_peak > 0.9


def test_intrastep_amplify_and_fallback():
    g = np.array([[0.8, 1.2, 1.0, 1.0]])
    amp = IntraStep(g, 4, amplify=2.0).sample(np.random.default_rng(0))
    assert amp.mean() == pytest.approx(1.0) and amp.max() == pytest.approx(1.4)
    assert (IntraStep.flat(10).sample(np.random.default_rng(0)) == 1).all()


def test_intrastep_from_agg23(fake_agg23):
    assert main(["prepare", "cesnet_agg23"]) == 0
    it = IntraStep.from_dataset("cesnet_agg23", 600)
    assert it.enabled and it.windows.shape[1] == 10 and len(it.windows) >= 400
    assert np.allclose(it.windows.mean(axis=1), 1.0)


def test_intrastep_missing_dataset_warns(env_dirs):
    with pytest.warns(UserWarning):
        it = IntraStep.from_dataset("cesnet_agg23", 600)
    assert not it.enabled


def test_utilization_sla_for_upf():
    p = replace(load_profile("upf_oai_1core"), startup=StartupSpec(15, 15, "fixed"))
    sim = Simulator(p, 300, c_max=40)
    sim.reset(10, seed=0)
    assert sim.step(10 * 665 * 0.85, target=10).V == 0
    assert sim.step(10 * 665 * 0.95, target=10).V == 1


# ---------------- mô phỏng từng gói
def test_packet_sim_matches_mm1():
    rng = np.random.default_rng(0)
    p95, cnt = p95_by_segment(np.full(5, 800.0), 60, 1000.0, rng)
    assert cnt.sum() > 200_000
    assert np.nanmedian(p95) == pytest.approx(Q.p95_s(800, 1, 1000), rel=0.10)


# ---------------- lệnh check-sim trên dữ liệu giả
def test_check_sim_cli(fake_ts24, fake_agg23, capsys):
    assert main(["prepare", "cesnet_ts24"]) == 0
    assert main(["prepare", "cesnet_agg23"]) == 0
    scn = yaml.safe_load((REPO / "configs/scenarios/A_fw_cesnet.yaml").read_text(encoding="utf-8"))
    scn["name"] = "fake"
    scn["split"] = {"train": ["2023-10-09", "2023-10-19"], "val": ["2023-10-19", "2023-10-21"],
                    "test": ["2023-10-21", "2023-10-23"]}
    scn["series"] = {"train": ["inst_0000", "inst_0003"], "unseen": []}
    f = Path(fake_ts24["path"]).parent / "fake.yaml"   # Path: chạy đúng cả trên Windows (dấu \\)
    f.write_text(yaml.safe_dump(scn, allow_unicode=True), encoding="utf-8")
    f = str(f)
    code = main(["check-sim", "--scenario", f, "--steps", "4"])
    out = capsys.readouterr().out
    assert code == 0, out
    assert "ĐẠT" in out and "cesnet_agg23" in out
    assert main(["provenance", "--scenario", f]) == 0
    assert "c_max từ" in capsys.readouterr().out


def test_series_load_fills_gaps(fake_ts24):
    from nfvscale.scenario import load_scenario, series_load
    assert main(["prepare", "cesnet_ts24"]) == 0
    scn = load_scenario("A_fw_cesnet")
    scn.split["train"] = (pd.Timestamp("2023-10-09", tz="UTC"), pd.Timestamp("2023-10-23", tz="UTC"))
    s = series_load(scn, "inst_0002", "train")
    assert len(s) == 14 * 144 and s["load"].notna().all() and s["filled"].sum() == len(fake_ts24["missing"][2])
