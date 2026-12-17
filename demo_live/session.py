"""Phiên demo chạy thật: nối tập dữ liệu CESNET + LiveForecaster (TFT) + Policy của NFVScaleGym
với cụm container Firewall thật trên Docker.
"""
from __future__ import annotations

import re
from dataclasses import replace

import numpy as np
import pandas as pd

from demo_live.calibrate import load_calibration, run_calibration
from demo_live.docker_ctrl import DockerFirewallController
from demo_live.live_run import LiveEpisodeRun
from nfvscale.demo.live import LiveForecaster
from nfvscale.demo.session import DEFAULT_MODEL, METHODS, MULT_RANGE, size_group
from nfvscale.env.episode import LOOKBACK, DayData, ScenarioData
from nfvscale.env.observation import ACTIONS, MARGINS
from nfvscale.forecast.neural_common import load_model
from nfvscale.policies import Policy, make_policy
from nfvscale.policies.forecast import ForecastPolicy
from nfvscale.policies.rl import RLPolicy
from nfvscale.policies.static import Static
from nfvscale.rl.spec import RLSpec, is_rl
from nfvscale.scenario import Scenario, load_scenario


class LiveDemoSession:
    """Quản lý 1 cụm Docker Firewall chạy thật và lưu lịch sử nhiều lượt chạy (vd HPA vs TFT/PPO) để so sánh."""

    def __init__(
        self,
        scenario_name: str = "A_fw_cesnet",
        series_id: str = "inst_0068",
        day: str = "2024-07-05",
        policy: str = "hpa",
        mode: str = "l4",
        start_hour: int = 6,
        step_real_s: float = 5.0,
        init_delay_s: float = 2.0,
        fw_rules: int = 1200,
        max_containers: int = 10,
    ):
        self.full_scn: Scenario = load_scenario(scenario_name)
        self.day_name = ""
        self.start_hour = int(start_hour)
        self.start_step = int(self.start_hour * 3600 // self.full_scn.step_s)
        self.step_real_s = max(2.0, float(step_real_s))
        self.intra = self.full_scn.make_intrastep()
        self.ctrl = DockerFirewallController(
            mode=mode,
            init_delay_s=init_delay_s,
            fw_rules=fw_rules,
            max_containers=max_containers,
        )

        self._nets: dict[str, tuple] = {}
        self._pols: dict[str, Policy] = {}
        self.methods = {k: v for k, v in METHODS.items() if self._trained(k)}
        self.methods.setdefault(policy, policy)

        unseen = set(self.full_scn.unseen_series)
        all_data = ScenarioData(self.full_scn, "all")
        self.test_days: dict[str, list[DayData]] = {}
        for d in all_data.days("test"):
            self.test_days.setdefault(d.series.series_id, []).append(d)
        self.institutions = [
            {"id": k, "peak": v.c_static, "size": size_group(v.c_static), "unseen": k in unseen}
            for k, v in all_data.series.items()
        ]
        self.institutions.sort(key=lambda x: (-x["peak"], x["id"]))

        self.live: LiveForecaster | None = None
        # Lưu các lượt đã chạy (key: series|day|mode|policy) để vẽ chồng so sánh trực tiếp
        self.saved_runs: dict[str, dict] = {}
        self.last_attack: dict | None = None

        self.ctrl.ensure_infra()
        self.calib = load_calibration(mode)
        self.configure(series_id=series_id, policy=policy, mode=mode, day=day, start_hour=start_hour, step_real_s=step_real_s)

    def _trained(self, spec: str) -> bool:
        base = spec.partition("+")[0]
        return not is_rl(base) or bool(RLSpec.parse(base).trained_seeds(self.full_scn.name))

    @staticmethod
    def _forecast_model(spec: str) -> str | None:
        m = re.search(r"fcast:([^:@+]+)", spec)
        return m.group(1) if m else None

    # ------------------------------------------------------------------ cấu hình & khởi tạo
    def configure(
        self,
        series_id: str | None = None,
        policy: str | None = None,
        mode: str | None = None,
        day: str | None = None,
        start_hour: int | None = None,
        step_real_s: float | None = None,
        save_current: bool = True,
    ) -> None:
        # Lưu lượt cũ nếu đã chạy được ít nhất 2 bước thật
        if save_current and hasattr(self, "history") and len(self.history) >= 2:
            self._save_current_run()

        sid = series_id or self.series_id
        pol_spec = policy or self.policy_spec
        new_mode = mode or self.ctrl.mode
        new_day = str(pd.Timestamp(day).date()) if day else self.day_name
        if sid not in self.full_scn.all_series:
            raise ValueError(f"Không có institution {sid}")
        if pol_spec not in self.methods:
            raise ValueError(f"Không có policy '{pol_spec}'. Có: {', '.join(self.methods)}")
        if new_mode not in ("l4", "l7"):
            raise ValueError("mode phải là 'l4' hoặc 'l7'")

        if start_hour is not None:
            self.start_hour = int(start_hour)
            self.start_step = int(self.start_hour * 3600 // self.full_scn.step_s)
        if step_real_s is not None:
            self.step_real_s = max(2.0, min(15.0, float(step_real_s)))

        model = self._forecast_model(pol_spec) or DEFAULT_MODEL
        same_live = self.live is not None and (self.live.sid, self.live.name) == (sid, model)
        if not (same_live and new_day == self.day_name):
            scn = replace(self.full_scn, train_series=[sid], unseen_series=[])
            d = ScenarioData(scn).day(sid, new_day)
            if model not in self._nets:
                self._nets[model] = load_model(scn, model)
            if not self._enough_data(d, int(self._nets[model][3]["H"])):
                raise ValueError(f"Ngày {new_day} nằm ngoài dữ liệu của {sid}")
            if not same_live:
                self.live = LiveForecaster(scn, model, sid, self._nets[model])
            self.scn = scn
            self._real_day = d
            self.day_name = new_day

        self.series_id = sid
        self.policy_spec = pol_spec
        self.ctrl.set_mode(new_mode)
        self.calib = load_calibration(new_mode)
        self.reset()

    @staticmethod
    def _enough_data(d: DayData, horizon: int) -> bool:
        """Bước cuối ngày vẫn phải có đủ horizon bước phía sau, vì TFT cần lịch của các bước đó."""
        return d.start >= LOOKBACK and d.start + d.steps + horizon <= len(d.series.load)

    def _save_current_run(self) -> None:
        key = f"{self.series_id}|{self.day_name}|{self.ctrl.mode}|{self.policy_spec}"
        last = self.history[-1]
        self.saved_runs[key] = {
            "key": key,
            "series": self.series_id,
            "day": self.day_name,
            "mode": self.ctrl.mode,
            "policy": self.policy_spec,
            "label": self.methods.get(self.policy_spec, self.policy_spec),
            "total": last["total"],
            "points": [
                {
                    "t": h["t"],
                    "time": h["time"],
                    "target": h["target"],
                    "ready": h["ready"],
                    "p95_ms": h["p95_ms"],
                    "drop": h["drop"],
                    "cpu_util": h["cpu_util"],
                    "viol": h["viol_frac"] > 0,
                }
                for h in self.history
            ],
        }

    def reset(self) -> None:
        """Dọn cụm firewall cũ, tua lịch sử đến start_hour và bật số container khởi đầu thật."""
        s = self._real_day.series
        self.day = replace(self._real_day, series=replace(s, load=s.load.copy()))
        self.multipliers: dict[int, float] = {}

        pol = self._pols.setdefault(self.policy_spec, make_policy(self.policy_spec))
        self._use_live_forecast(pol)
        self.pol = pol
        self.run = LiveEpisodeRun(self.scn, self.day, self.intra, seed=0)
        self.pol.reset(self.run)
        self.live.reset(self.multipliers)

        # Tua nhanh lịch sử 00:00 -> start_hour (không chạy Docker cho giai đoạn trước giờ bắt đầu)
        self.run.fast_forward_history(self.start_step)
        c_init = max(1, min(self.run.c_initial, self.ctrl.max_containers))

        # Khởi tạo cụm container firewall thật với đúng c_init instance ở trạng thái READY
        self.ctrl.cleanup_firewalls()
        self.ctrl.scale_to(c_init, wait_ready=True)
        self.ctrl.reset_lb_stats()
        self.run.sim.sync(self.ctrl.ready_count, self.ctrl.pending_remaining_s())

        self.history: list[dict] = []
        self.last_attack = None
        self.containers_snapshot = self.ctrl.poll_metrics()

    def _use_live_forecast(self, pol) -> None:
        inner = getattr(pol, "inner", pol)
        if isinstance(inner, ForecastPolicy):
            inner.f = self.live
        elif isinstance(inner, RLPolicy):
            inner.use_forecaster(self.live)
        if inner is not pol:
            pol.filter.f = self.live

    @property
    def t(self) -> int:
        return self.run.t

    @property
    def done(self) -> bool:
        return self.run.done

    # ------------------------------------------------------------------ chạy 1 bước THẬT
    def step(self, multiplier: float = 1.0) -> dict:
        """Chạy 1 bước thực tế: dự báo TFT -> policy quyết định -> scale Docker thật -> bơm tải thật -> đo thật."""
        if self.done:
            raise RuntimeError("Đã chạy hết ngày trong dữ liệu.")

        m = float(np.clip(multiplier, *MULT_RANGE))
        t, s = self.t, self.day.series

        # 1. Dự báo TFT trực tiếp (trước khi nhìn thấy tải bước t)
        forecast = self.live.quantiles(self.run)

        # 2. Policy quyết định số container firewall mục tiêu (có giới hạn an toàn cho máy)
        self.run.sim.sync(self.ctrl.ready_count, self.ctrl.pending_remaining_s())
        prev_target = self.history[-1]["target"] if self.history else self.run.sim.c_total
        raw_target = int(self.pol.act(self.run))
        target = int(np.clip(raw_target, s.c_min, min(s.c_max, self.ctrl.max_containers)))
        reason = self._reason(self.pol, self.run)

        c_ready0 = self.ctrl.ready_count
        c_start0 = self.ctrl.starting_count

        # 3. Scale cụm container firewall THẬT trên Docker (bất đồng bộ -> thể hiện đúng startup delay thật!)
        added, removed = self.ctrl.scale_to(target, wait_ready=False)

        # 4. Cập nhật tải thực tế bước t = tải CESNET x hệ số bơm tải
        lam_cesnet = float(self._real_day.series.load[self.day.start + t] * m)
        s.load[self.day.start + t] = lam_cesnet
        self.multipliers[t] = m

        # Chuyển tải CESNET (pps) + dao động từng phút (AGG23) sang tốc độ bơm tải thật theo hệ số K đã hiệu chuẩn
        scale_k = float(self.calib["scale_k"])
        n_slices = max(2, int(round(self.step_real_s)))
        g_row = self.run.G[t]
        g_idx = np.linspace(0, len(g_row) - 1, n_slices).astype(int)
        g_sub = g_row[g_idx]
        rates_real = [max(5.0, float(lam_cesnet * g * scale_k)) for g in g_sub]

        # 5. Bơm lưu lượng thật xuyên qua Load Balancer -> N x Firewall (0.25 vCPU) -> Backend!
        p = self.scn.profile
        meas = self.ctrl.run_traffic_step(
            rates=rates_real,
            slice_s=self.step_real_s / n_slices,
            sla_ms=p.sla_p95_ms,
            max_drop=p.max_drop,
            timeout_ms=250,
        )

        # 6. Tính utilization thật cho vòng phản hồi của HPA / RL
        cpu_util = float(meas["cpu_util"])
        c_eff = float(max(0.5, meas["c_eff"]))
        load_util = float(meas["actual_rate"]) / max(1.0, c_eff * float(self.calib["mu_real"]))
        rho_eff = max(cpu_util, load_util) if (meas["drop_rate"] > 0.01 or meas["p95_ms"] > p.sla_p95_ms * 1.5) \
            else (0.7 * cpu_util + 0.3 * load_util if cpu_util > 0.02 else load_util)

        ready_end = self.ctrl.ready_count
        pending_end = self.ctrl.pending_remaining_s()

        # 7. Ghi nhận vào LiveEpisodeRun để bước sau HPA/RL nhìn đúng kết quả thật vừa đo
        self.run.record_real_step(
            lam=lam_cesnet,
            target=target,
            added=added,
            removed=removed,
            c_ready0=c_ready0,
            c_start0=c_start0,
            c_eff=c_eff,
            rho_measured=rho_eff,
            p95_ms=float(meas["p95_ms"]),
            drop=float(meas["drop_rate"]),
            viol_frac=float(meas["viol_frac"]),
            sent=int(meas["sent"]),
            dropped_pkts=int(meas["dropped"]),
            ready_end=ready_end,
            pending_end=pending_end,
        )

        self.containers_snapshot = meas["containers"]
        live_res = self.run.results[self.start_step:]
        total_sent = sum(x.arrived for x in live_res)
        total_dropped = sum(x.dropped for x in live_res)
        total = {
            "sla_ok": 1.0 - float(np.mean([x.V for x in live_res])),
            "inst_hours": float(sum(x.inst_hours for x in live_res)),
            "loss": float(total_dropped / total_sent) if total_sent > 0 else 0.0,
            "scales": int(sum(x.added > 0 or x.removed > 0 for x in live_res)),
            "steps_live": len(live_res),
        }

        record = {
            "t": t,
            "time": f"{self.day.day + pd.Timedelta(seconds=t * self.scn.step_s):%H:%M}",
            "mult": m,
            "lam": lam_cesnet,
            "real_rate": float(meas["actual_rate"]),
            "target_real_rate": round(float(np.mean(rates_real)), 1),
            "need": int(min(self.run.c_star()[t], self.ctrl.max_containers)),
            "forecast": {
                "p10": forecast[:, 0].tolist(),
                "p50": forecast[:, 1].tolist(),
                "p90": forecast[:, 2].tolist(),
            },
            "target": target,
            "change": target - prev_target,
            "raw_target": raw_target,
            "added": added,
            "removed": removed,
            "ready": ready_end,
            "starting": len(pending_end),
            "c_eff": c_eff,
            "cpu_util": round(cpu_util, 4),
            "rho": round(rho_eff, 4),
            "p50_ms": float(meas["p50_ms"]),
            "p95_ms": float(meas["p95_ms"]),
            "p99_ms": float(meas["p99_ms"]),
            "drop": float(meas["drop_rate"]),
            "sent": int(meas["sent"]),
            "dropped": int(meas["dropped"]),
            "viol_frac": float(meas["viol_frac"]),
            "seconds": meas["seconds"],
            "containers": self.containers_snapshot,
            "reason": reason,
            "total": total,
            "done": self.done,
        }
        self.history.append(record)
        return record

    def _reason(self, pol, run) -> dict:
        inner = getattr(pol, "inner", pol)
        if isinstance(inner, ForecastPolicy):
            return {
                "kind": "forecast",
                "quantile": inner.q,
                "load": float(np.nanmax(inner.quantile_path(run, inner.lead + 1))),
            }
        if isinstance(inner, RLPolicy):
            m = inner.current
            if m.cfg.action == "margin":
                return {"kind": "margin", "load": m.amap.reference_load(run), "margin": float(MARGINS[m.last_action])}
            return {"kind": "delta", "delta": int(ACTIONS[m.last_action])}
        if isinstance(inner, Static):
            return {"kind": "static"}
        return {"kind": "rho", "rho": min(float(run.results[-1].rho), 9.99) if run.results else None}

    def calibrate(self) -> dict:
        self.calib = run_calibration(self.ctrl, mode=self.ctrl.mode, sla_ms=self.scn.profile.sla_p95_ms, verbose=True)
        self.reset()
        return self.calib

    def attack_probe(self, count: int = 20) -> dict:
        self.last_attack = self.ctrl.run_attack_probe(count=count)
        self.containers_snapshot = self.last_attack.get("containers", self.containers_snapshot)
        return self.last_attack

    def delete_saved_run(self, key: str) -> None:
        self.saved_runs.pop(key, None)

    def clear_saved_runs(self) -> None:
        self.saved_runs.clear()

    def info(self) -> dict:
        p, s = self.scn.profile, self.day.series
        pre_load = [
            {"t": i, "time": f"{self.day.day + pd.Timedelta(seconds=i * self.scn.step_s):%H:%M}", "lam": float(self.day.lam[i])}
            for i in range(self.start_step)
        ]
        comparable = [
            v for v in self.saved_runs.values()
            if v["series"] == self.series_id and v.get("day") == self.day_name and v["mode"] == self.ctrl.mode
        ]
        days = sorted({
            self.day_name,
            *(str(d.day.date()) for d in self.test_days.get(s.series_id, []) if self._enough_data(d, self.live.H)),
        })
        return {
            "scenario": self.scn.name,
            "series": s.series_id,
            "is_unseen": s.series_id in self.full_scn.unseen_series,
            "institutions": self.institutions,
            "day": str(self.day.day.date()),
            "days": days,
            "mode": self.ctrl.mode,
            "policy": self.policy_spec,
            "policy_label": self.methods.get(self.policy_spec, self.policy_spec),
            "methods": self.methods,
            "start_hour": self.start_hour,
            "start_step": self.start_step,
            "step_real_s": self.step_real_s,
            "mu": p.capacity,
            "sla_ms": p.sla_p95_ms,
            "max_drop": p.max_drop,
            "c_min": s.c_min,
            "c_max": min(s.c_max, self.ctrl.max_containers),
            "max_containers": self.ctrl.max_containers,
            "steps": self.day.steps,
            "model": self.live.name,
            "mult_range": MULT_RANGE,
            "calib": self.calib,
            "containers": self.containers_snapshot,
            "pre_load": pre_load,
            "history": self.history,
            "saved_runs": comparable,
            "last_attack": self.last_attack,
        }
