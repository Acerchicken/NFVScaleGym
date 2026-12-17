"""Unit test cho module demo_live (hỗ trợ tối đa 2 cụm Docker Firewall chạy song song & 10 lát đo/bước)."""
from __future__ import annotations

import json
import threading
import urllib.request

import numpy as np
import pytest

from demo_live.calibrate import run_calibration
from demo_live.live_run import LiveEpisodeRun
from demo_live.server import make_server
from demo_live.session import LiveDemoSession
from nfvscale.cli import main
from nfvscale.env.episode import ScenarioData
from nfvscale.policies import make_policy
from nfvscale.scenario import load_scenario
from test_phase4_env import fake_scn  # noqa: F401


class FakeDockerController:
    """Giả lập tối đa 2 cụm Docker Firewall chạy song song thật (0.25 vCPU) để test orchestrator & server."""

    def __init__(self, mode: str = "l4", mu_real: float = 800.0, max_containers: int = 8):
        self.mode = mode
        self.mu_real = mu_real
        self.max_containers = max_containers
        self.fw_rules = 1200
        self._ready = {0: 1, 1: 0}
        self._starting = {0: 0, 1: 0}
        self.calls: list[tuple] = []

    def ensure_infra(self, rebuild: bool = False) -> None:
        self.calls.append(("ensure_infra", rebuild))

    def set_mode(self, mode: str) -> None:
        if mode not in ("l4", "l7"):
            raise ValueError("bad mode")
        self.mode = mode

    def cleanup_firewalls(self, lane: int | None = None) -> None:
        targets = [lane] if lane is not None else [0, 1]
        for ln in targets:
            self._ready[ln] = 0
            self._starting[ln] = 0

    def ready_count(self, lane: int = 0) -> int:
        return self._ready.get(lane, 0)

    def starting_count(self, lane: int = 0) -> int:
        return self._starting.get(lane, 0)

    def total_count(self, lane: int = 0) -> int:
        return self.ready_count(lane) + self.starting_count(lane)

    def pending_remaining_s(self, lane: int = 0) -> list[float]:
        return [1.0] * self._starting.get(lane, 0)

    def scale_to(self, target: int, wait_ready: bool = False, lane: int = 0) -> tuple[int, int]:
        want = max(1, min(int(target), self.max_containers))
        cur = self.total_count(lane)
        added = max(0, want - cur)
        removed = max(0, cur - want)
        if wait_ready:
            self._ready[lane] = want
            self._starting[lane] = 0
        else:
            if added:
                self._starting[lane] += added
            elif removed:
                cut_s = min(removed, self._starting[lane])
                self._starting[lane] -= cut_s
                self._ready[lane] = max(1, self._ready[lane] - (removed - cut_s))
        self.calls.append(("scale_to", lane, want, wait_ready))
        return added, removed

    def reset_lb_stats(self) -> None:
        pass

    def poll_metrics(self, lane: int = 0) -> list[dict]:
        return [
            {
                "lane": lane,
                "slot": i + 1,
                "name": f"nfv-fw-l{lane}-{i + 1}",
                "ip": f"172.25.{lane}.{10 + i}",
                "mode": self.mode,
                "state": "ready",
                "fw_engine": "nftables",
                "rules_count": self.fw_rules,
                "cpu_pct_raw": 12.5,
                "cpu_util": 0.5,
                "mem_usage": "8MiB / 128MiB",
                "allowed": 500,
                "blocked": 0,
                "kernel_packets": 520,
                "lb_forwarded": 500,
                "age_s": 5.0,
                "startup_s": 2.1,
            }
            for i in range(self._ready.get(lane, 0))
        ]

    def poll_metrics_all(self) -> dict[int, list[dict]]:
        return {0: self.poll_metrics(0), 1: self.poll_metrics(1)}

    def _run_lane(self, lane: int, rates, slice_s, sla_ms, max_drop) -> dict:
        c_eff = max(0.5, self._ready[lane] + 0.5 * self._starting[lane])
        self._ready[lane] += self._starting[lane]
        self._starting[lane] = 0

        mean_rate = float(np.mean(rates))
        util = mean_rate / (c_eff * self.mu_real)
        p95 = 1.5 if util < 0.8 else (8.0 if util < 1.0 else 35.0)
        drop = 0.0 if util <= 1.0 else min(0.5, (util - 1.0) / util)
        viol = 1.0 if (p95 > sla_ms or drop > max_drop) else 0.0
        sent = int(round(sum(rates) * slice_s))
        dropped = int(round(sent * drop))
        return {
            "lane": lane,
            "mode": self.mode,
            "duration_s": len(rates) * slice_s,
            "sent": sent,
            "received": sent - dropped,
            "dropped": dropped,
            "drop_rate": drop,
            "actual_rate": mean_rate,
            "p50_ms": p95 * 0.6,
            "p95_ms": p95,
            "p99_ms": p95 * 1.2,
            "max_ms": p95 * 1.4,
            "viol_frac": viol,
            "c_eff": c_eff,
            "cpu_util": min(1.0, util),
            "seconds": [
                {"sec": i, "target_rate": r, "sent": max(1, int(r * slice_s)), "received": max(0, int(r * slice_s * (1 - drop))),
                 "dropped": int(r * slice_s * drop), "drop_rate": drop, "p50_ms": p95 * 0.6, "p95_ms": p95,
                 "p99_ms": p95 * 1.2, "viol": viol > 0}
                for i, r in enumerate(rates)
            ],
            "containers": self.poll_metrics(lane),
        }

    def run_parallel_traffic_step(self, active_lanes, rates, slice_s=0.5, sla_ms=6.0, max_drop=0.001, timeout_ms=250, startup_s=0.0) -> dict[int, dict]:
        self.startup_s = startup_s
        return {ln: self._run_lane(ln, rates, slice_s, sla_ms, max_drop) for ln in active_lanes}

    def run_traffic_step(self, rates, slice_s=0.5, sla_ms=6.0, max_drop=0.001, timeout_ms=250, lane=0) -> dict:
        return self._run_lane(lane, rates, slice_s, sla_ms, max_drop)

    def run_attack_probe(self, count: int = 20, lane: int = 0) -> dict:
        return {
            "lane": lane,
            "mode": self.mode,
            "attack_sent": count,
            "blocked": count,
            "passed": 0,
            "clean_sent": 5,
            "clean_passed": 5,
            "samples": [{"kind": "SQLi" if self.mode == "l7" else "BAD!", "action": "DROPPED"}],
            "containers": self.poll_metrics(lane),
        }


def test_calibration_sweep(tmp_path, monkeypatch):
    import demo_live.calibrate as cal_mod
    monkeypatch.setattr(cal_mod, "CALIB_FILE", tmp_path / "calibration.json")
    fake = FakeDockerController(mode="l4", mu_real=900.0)
    res = run_calibration(fake, mode="l4", sla_ms=6.0, verbose=False)
    assert res["calibrated"] is True
    assert res["mu_real"] == pytest.approx(0.8 * 900.0 / cal_mod.RHO_SLA, rel=0.05)   # fake vượt SLA ở 80 % mu
    assert (tmp_path / "calibration.json").exists()


def test_live_episode_run_with_hpa(fake_scn):
    scn = load_scenario(fake_scn)
    sd = ScenarioData(scn, "all")
    sid = scn.train_series[0]
    day = str(scn.split["val"][0].date())
    run = LiveEpisodeRun(scn, sd.day(sid, day), scn.make_intrastep(), seed=0)
    pol = make_policy("hpa")
    pol.reset(run)
    run.fast_forward_history(6)
    assert run.t == 6 and len(run.results) == 6
    target = pol.act(run)
    assert target >= 1
    run.record_real_step(
        lam=1000.0, target=target, added=0, removed=0,
        c_ready0=target, c_start0=0, c_eff=float(target),
        rho_measured=0.95, p95_ms=12.0, drop=0.0, viol_frac=1.0,
        sent=500, dropped_pkts=0, ready_end=target, pending_end=[],
    )
    assert pol.act(run) > target


def test_dual_lane_live_session_and_server_api(fake_scn, env_dirs, monkeypatch, tmp_path):
    pytest.importorskip("pytorch_forecasting")
    import demo_live.calibrate as cal_mod
    import demo_live.session as sess_mod

    monkeypatch.setenv("NFV_RUNS", str(env_dirs / "runs"))
    monkeypatch.setattr(cal_mod, "CALIB_FILE", tmp_path / "calibration.json")
    assert main(["forecast-train", "--scenario", fake_scn, "--model", "tft_q", "--epochs", "1",
                 "--batches", "2", "--batch-size", "16"]) == 0

    fake_ctrl = FakeDockerController(mode="l4", mu_real=850.0)
    monkeypatch.setattr(sess_mod, "DockerFirewallController", lambda **kw: fake_ctrl)

    scn = load_scenario(fake_scn)
    sid = scn.unseen_series[0]
    day = str(scn.split["val"][0].date())
    sess = LiveDemoSession(
        scenario_name=fake_scn,
        series_id=sid,
        day=day,
        policies=("hpa", "fcast:tft_q"),
        mode="l4",
        start_hour=1,
        step_real_s=2.0,
    )

    # Chạy 2 bước song song cho 2 làn (HPA & Forecast-P90), kiểm tra đủ 10 lát phút con đo thật
    s1 = sess.step(1.0)
    s2 = sess.step(2.0)
    assert s1["t"] == 6 and s2["t"] == 7 and s2["mult"] == 2.0
    assert s1["wall_s"] >= 0.0      # trang web dùng để chọn nhịp phát
    # Container mới nhận tải trễ đúng tỉ lệ startup time / bước 10 phút
    assert fake_ctrl.startup_s == pytest.approx(scn.profile.startup.median_s / scn.step_s * 2.0)
    assert len(s1["lanes"]) == 2
    assert len(s1["lanes"][0]["minutes"]["p95_ms"]) == 10
    assert len(s1["lanes"][1]["minutes"]["p95_ms"]) == 10
    assert s1["lanes"][1]["reason"]["kind"] == "forecast"
    assert "p10" in s1["forecast"]

    # Đổi sang 1 làn chế độ L7 -> 2 lượt L4 trước được giữ lại nếu quay lại L4
    sess.configure(policies=("fcast:tft_q+o1",), mode="l4", save_current=True)
    assert len(sess.info()["saved_runs"]) == 2
    assert len(sess.info()["policies"]) == 1

    # Kiểm tra Web Server API (kèm /api/containers, /api/attack cho cả 2 làn)
    sess.configure(policies=("hpa", "fcast:tft_q"), mode="l7", save_current=False)
    srv = make_server(sess, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        html = urllib.request.urlopen(url + "/").read().decode("utf-8")
        assert "Co giãn Firewall thật" in html
        info = json.load(urllib.request.urlopen(url + "/api/info"))
        assert info["mode"] == "l7" and info["max_lanes"] == 2 and info["minutes"] == 10
        assert len(info["policies"]) == 2 and info["institutions"] and info["days"]
        atk = json.load(urllib.request.urlopen(url + "/api/attack", data=b'{"count":10}'))
        assert atk["blocked"] == 20 and atk["clean_passed"] == 10 and atk["lanes_tested"] == [0, 1]
        st = json.load(urllib.request.urlopen(url + "/api/step", data=b'{"mult":1.5}'))
        assert st["t"] == 6 and len(st["lanes"]) == 2 and len(st["lanes"][0]["minutes"]["p95_ms"]) == 10
        ct = json.load(urllib.request.urlopen(url + "/api/containers"))
        assert len(ct["containers_by_lane"]) == 2
    finally:
        srv.shutdown()
        srv.server_close()
