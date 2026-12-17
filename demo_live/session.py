"""Phiên demo chạy thật: nối tập dữ liệu CESNET + LiveForecaster (TFT) + Policy của NFVScaleGym
với 1 hoặc 2 cụm container Firewall chạy SONG SONG thật trên Docker, đo chi tiết 10 lát (= 10 phút) mỗi bước.
"""
from __future__ import annotations

import concurrent.futures
import re
import time
from dataclasses import replace

import numpy as np
import pandas as pd

from demo_live.calibrate import load_calibration, run_calibration
from demo_live.docker_ctrl import MAX_LIVE_LANES, DockerFirewallController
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
    """Quản lý 1–2 cụm Docker Firewall chạy song song thật và lưu lịch sử lượt trước để so sánh thêm."""

    def __init__(
        self,
        scenario_name: str = "A_fw_cesnet",
        series_id: str = "inst_0048",
        day: str = "2024-07-05",
        policies: tuple[str, ...] | None = None,
        mode: str = "l4",
        start_hour: int = 6,
        step_real_s: float = 6.0,
        fw_rules: int | None = None,
        max_containers: int = 16,
    ):
        self.full_scn: Scenario = load_scenario(scenario_name)
        self.day_name = ""
        self.start_hour = int(start_hour)
        self.start_step = int(self.start_hour * 3600 // self.full_scn.step_s)
        self.step_real_s = max(2.0, float(step_real_s))
        self.intra = self.full_scn.make_intrastep()
        # Năng lực đo được phụ thuộc số luật, nên mặc định dùng đúng số luật của lần hiệu chuẩn.
        calibrated_rules = load_calibration("l4").get("fw_rules")
        if fw_rules is None:
            fw_rules = calibrated_rules or 1200
        elif calibrated_rules not in (None, fw_rules):
            raise ValueError(f"Lần hiệu chuẩn gần nhất dùng {calibrated_rules} luật, không phải {fw_rules}. "
                             f"Hãy chạy: python -m demo_live calibrate --fw-rules {fw_rules}")
        self.ctrl = DockerFirewallController(
            mode=mode,
            fw_rules=fw_rules,
            max_containers=max_containers,
        )

        self._nets: dict[str, tuple] = {}
        self._pols: dict[tuple[int, str], Policy] = {}
        self.methods = {k: v for k, v in METHODS.items() if self._trained(k)}

        if policies is None:
            second = "ppo_lag:fcast:tft_q@margin" if "ppo_lag:fcast:tft_q@margin" in self.methods else "fcast:tft_q+o1"
            policies = ("hpa", second)
        for spec in policies:
            self.methods.setdefault(spec, spec)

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
        self.saved_runs: dict[str, dict] = {}
        self.last_attack: dict | None = None

        self.ctrl.ensure_infra()
        self.calib = load_calibration(mode)
        self.configure(
            series_id=series_id,
            policies=tuple(policies),
            mode=mode,
            day=day,
            start_hour=start_hour,
            step_real_s=step_real_s,
            save_current=False,
        )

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
        policies: tuple[str, ...] | list[str] | None = None,
        mode: str | None = None,
        day: str | None = None,
        start_hour: int | None = None,
        step_real_s: float | None = None,
        save_current: bool = True,
    ) -> None:
        if save_current and hasattr(self, "history") and len(self.history) >= 2:
            self._save_current_runs()

        sid = series_id or self.series_id
        pols = tuple(policies) if policies is not None else self.policies
        new_mode = mode or self.ctrl.mode
        new_day = str(pd.Timestamp(day).date()) if day else self.day_name

        if sid not in self.full_scn.all_series:
            raise ValueError(f"Không có institution {sid}")
        if not 1 <= len(pols) <= MAX_LIVE_LANES or any(p not in self.methods for p in pols):
            raise ValueError(f"Cần 1 đến {MAX_LIVE_LANES} phương pháp trong danh sách: {', '.join(self.methods)}")
        models = {self._forecast_model(p) for p in pols} - {None}
        if len(models) > 1:
            raise ValueError("Demo chỉ nhận một model dự báo cho mỗi phiên")
        if new_mode not in ("l4", "l7"):
            raise ValueError("mode phải là 'l4' hoặc 'l7'")

        if start_hour is not None:
            self.start_hour = int(start_hour)
            self.start_step = int(self.start_hour * 3600 // self.full_scn.step_s)
        if step_real_s is not None:
            self.step_real_s = max(2.0, min(15.0, float(step_real_s)))

        model = models.pop() if models else DEFAULT_MODEL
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
        self.policies = pols
        self.ctrl.set_mode(new_mode)
        self.calib = load_calibration(new_mode)
        self.reset()

    @staticmethod
    def _enough_data(d: DayData, horizon: int) -> bool:
        return d.start >= LOOKBACK and d.start + d.steps + horizon <= len(d.series.load)

    def _save_current_runs(self) -> None:
        last = self.history[-1]
        for i, pol_spec in enumerate(self.policies):
            key = f"{self.series_id}|{self.day_name}|{self.ctrl.mode}|{pol_spec}"
            self.saved_runs[key] = {
                "key": key,
                "series": self.series_id,
                "day": self.day_name,
                "mode": self.ctrl.mode,
                "policy": pol_spec,
                "label": self.methods.get(pol_spec, pol_spec),
                "total": last["lanes"][i]["total"],
                "points": [
                    {
                        "t": h["t"],
                        "time": h["time"],
                        "target": h["lanes"][i]["target"],
                        "ready": h["lanes"][i]["ready"],
                        "p95_ms": h["lanes"][i]["p95_ms"],
                        "drop": h["lanes"][i]["drop"],
                        "cpu_util": h["lanes"][i]["cpu_util"],
                        "viol": h["lanes"][i]["viol_frac"] > 0,
                    }
                    for h in self.history
                ],
            }

    def reset(self) -> None:
        """Dọn toàn bộ container cũ, tua lịch sử đến start_hour và bật song song container khởi đầu cho các làn."""
        s = self._real_day.series
        self.day = replace(self._real_day, series=replace(s, load=s.load.copy()))
        self.multipliers: dict[int, float] = {}
        self.runs: list[LiveEpisodeRun] = []
        self.pols: list[Policy] = []

        for i, spec in enumerate(self.policies):
            pol = self._pols.setdefault((i, spec), make_policy(spec))
            self._use_live_forecast(pol)
            run = LiveEpisodeRun(self.scn, self.day, self.intra, seed=0)
            pol.reset(run)
            run.fast_forward_history(self.start_step)
            self.runs.append(run)
            self.pols.append(pol)

        self.live.reset(self.multipliers)

        # Dọn mọi làn rồi bật SONG SONG container khởi đầu cho từng làn đang dùng
        self.ctrl.cleanup_firewalls()
        c_init = max(1, min(self.runs[0].c_initial, self.ctrl.max_containers))
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(self.runs)) as ex:
            futs = [ex.submit(self.ctrl.scale_to, c_init, True, i) for i in range(len(self.runs))]
            for f in futs:
                f.result()
        self.ctrl.reset_lb_stats()

        for i, run in enumerate(self.runs):
            run.sim.sync(self.ctrl.ready_count(i), self.ctrl.pending_remaining_s(i))

        self.history: list[dict] = []
        self.last_attack = None
        snap = self.ctrl.poll_metrics_all()
        self.containers_by_lane: list[list[dict]] = [snap.get(i, []) for i in range(len(self.runs))]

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
        return self.runs[0].t

    @property
    def done(self) -> bool:
        return self.runs[0].done

    # ------------------------------------------------------------------ chạy 1 bước THẬT (10 lát = 10 phút)
    def step(self, multiplier: float = 1.0) -> dict:
        """Chạy 1 bước thực tế song song cho tất cả các làn (1–2 cụm Docker thật) với 10 lát đo thật."""
        if self.done:
            raise RuntimeError("Đã chạy hết ngày trong dữ liệu.")

        t_start = time.perf_counter()
        m = float(np.clip(multiplier, *MULT_RANGE))
        t, s = self.t, self.day.series
        n_lanes = len(self.runs)

        # 1. Dự báo TFT dùng chung (trước khi nhìn tải bước t)
        forecast = self.live.quantiles(self.runs[0])

        # 2. Mỗi làn tự quyết định số container mục tiêu
        targets, raw_targets, reasons, prev_targets = [], [], [], []
        c_ready0_list, c_start0_list = [], []
        for i, (pol, run) in enumerate(zip(self.pols, self.runs)):
            run.sim.sync(self.ctrl.ready_count(i), self.ctrl.pending_remaining_s(i))
            prev_targets.append(self.history[-1]["lanes"][i]["target"] if self.history else run.sim.c_total)
            rt = int(pol.act(run))
            tg = int(np.clip(rt, s.c_min, min(s.c_max, self.ctrl.max_containers)))
            raw_targets.append(rt)
            targets.append(tg)
            reasons.append(self._reason(pol, run))
            c_ready0_list.append(self.ctrl.ready_count(i))
            c_start0_list.append(self.ctrl.starting_count(i))

        # 3. Scale cụm container Docker THẬT song song cho các làn. Docker chạy xong trước khi bơm tải;
        #    container mới chỉ nhận tải sau startup time (đúng tỉ lệ với bước 10 phút) trong lúc bơm.
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_lanes) as ex:
            scaled = list(ex.map(lambda i: self.ctrl.scale_to(targets[i], wait_ready=False, lane=i), range(n_lanes)))
        added_list = [a for a, _ in scaled]
        removed_list = [r for _, r in scaled]

        # 4. Cập nhật tải CESNET bước t và chia đúng k = 10 lát con (1 lát = 1 phút dữ liệu!)
        lam_cesnet = float(self._real_day.series.load[self.day.start + t] * m)
        s.load[self.day.start + t] = lam_cesnet
        self.multipliers[t] = m

        scale_k = float(self.calib["scale_k"])
        g_row = self.runs[0].G[t]             # k = 10 hệ số dao động từng phút từ AGG23
        n_slices = len(g_row)                 # 10 lát thật -> đồng hồ chạy từng phút 00..09!
        rates_real = [max(5.0, float(lam_cesnet * g * scale_k)) for g in g_row]

        # 5. Bơm lưu lượng thật SONG SONG vào các làn (Lane 0 & Lane 1 chạy cùng lúc!)
        p = self.scn.profile
        meas_by_lane = self.ctrl.run_parallel_traffic_step(
            active_lanes=list(range(n_lanes)),
            rates=rates_real,
            slice_s=self.step_real_s / n_slices,
            sla_ms=p.sla_p95_ms,
            max_drop=p.max_drop,
            timeout_ms=250,
            startup_s=p.startup.median_s / self.scn.step_s * self.step_real_s,
        )

        # 6. Ghi nhận số liệu đo thật cho từng làn
        lane_records = []
        self.containers_by_lane = []
        for i, run in enumerate(self.runs):
            meas = meas_by_lane[i]
            cpu_util = float(meas["cpu_util"])
            c_eff = float(max(0.5, meas["c_eff"]))
            load_util = float(meas["actual_rate"]) / max(1.0, c_eff * float(self.calib["mu_real"]))
            # Policy dùng rho = tải đo được / năng lực đã hiệu chuẩn, cùng định nghĩa với simulator.
            # CPU của container không tỉ lệ thuận với tải (gần 100 % từ khi tải còn dưới ngưỡng SLA) nên chỉ để hiển thị.
            rho_eff = load_util

            ready_end = self.ctrl.ready_count(i)
            pending_end = self.ctrl.pending_remaining_s(i)
            run.record_real_step(
                lam=lam_cesnet,
                target=targets[i],
                added=added_list[i],
                removed=removed_list[i],
                c_ready0=c_ready0_list[i],
                c_start0=c_start0_list[i],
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

            live_res = run.results[self.start_step:]
            total_sent = sum(x.arrived for x in live_res)
            total_dropped = sum(x.dropped for x in live_res)
            total = {
                "sla_ok": 1.0 - float(np.mean([x.V for x in live_res])),
                "inst_hours": float(sum(x.inst_hours for x in live_res)),
                "loss": float(total_dropped / total_sent) if total_sent > 0 else 0.0,
                "scales": int(sum(x.added > 0 or x.removed > 0 for x in live_res)),
                "steps_live": len(live_res),
            }

            secs = meas["seconds"]
            # Xây dựng mảng 10 phút con đo thật (khớp cấu trúc minutes của bản mô phỏng!)
            mu_real = float(self.calib["mu_real"])
            minutes_data = {
                "p95_ms": [float(x["p95_ms"]) for x in secs],
                "drop": [float(x["drop_rate"]) for x in secs],
                "viol": [bool(x["viol"]) for x in secs],
                "rate": [float(x["target_rate"]) for x in secs],
                "rho": [
                    round(min(9.99, float(x["target_rate"]) / max(1.0, c_eff * mu_real)), 3)
                    for x in secs
                ],
            }

            containers = meas["containers"]
            self.containers_by_lane.append(containers)
            lane_records.append({
                "lane": i,
                "policy": self.policies[i],
                "target": targets[i],
                "raw_target": raw_targets[i],
                "change": targets[i] - prev_targets[i],
                "added": added_list[i],
                "removed": removed_list[i],
                "ready": ready_end,
                "starting": len(pending_end),
                "c_eff": c_eff,
                "cpu_util": round(cpu_util, 4),
                "rho": round(rho_eff, 4),
                "real_rate": float(meas["actual_rate"]),
                "p50_ms": float(meas["p50_ms"]),
                "p95_ms": float(meas["p95_ms"]),
                "p99_ms": float(meas["p99_ms"]),
                "drop": float(meas["drop_rate"]),
                "sent": int(meas["sent"]),
                "dropped": int(meas["dropped"]),
                "viol_frac": float(meas["viol_frac"]),
                "minutes": minutes_data,
                "containers": containers,
                "reason": reasons[i],
                "total": total,
            })

        record = {
            "t": t,
            "time": f"{self.day.day + pd.Timedelta(seconds=t * self.scn.step_s):%H:%M}",
            "mult": m,
            "lam": lam_cesnet,
            "target_real_rate": round(float(np.mean(rates_real)), 1),
            "need": int(min(self.runs[0].c_star()[t], self.ctrl.max_containers)),
            "forecast": {
                "p10": forecast[:, 0].tolist(),
                "p50": forecast[:, 1].tolist(),
                "p90": forecast[:, 2].tolist(),
            },
            "lanes": lane_records,
            "done": self.done,
            "wall_s": round(time.perf_counter() - t_start, 2),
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

    def attack_probe(self, count: int = 20, lane: int | None = None) -> dict:
        target_lanes = [lane] if lane is not None else list(range(len(self.runs)))
        per_lane = {}
        total_sent = total_blocked = total_clean = total_clean_ok = 0
        samples = []
        for ln in target_lanes:
            res = self.ctrl.run_attack_probe(count=count, lane=ln)
            per_lane[str(ln)] = res
            total_sent += int(res.get("attack_sent", 0))
            total_blocked += int(res.get("blocked", 0))
            total_clean += int(res.get("clean_sent", 0))
            total_clean_ok += int(res.get("clean_passed", 0))
            if not samples:
                samples = res.get("samples", [])
        snap = self.ctrl.poll_metrics_all()
        self.containers_by_lane = [snap.get(i, []) for i in range(len(self.runs))]
        self.last_attack = {
            "mode": self.ctrl.mode,
            "lanes_tested": target_lanes,
            "attack_sent": total_sent,
            "blocked": total_blocked,
            "clean_sent": total_clean,
            "clean_passed": total_clean_ok,
            "samples": samples,
            "per_lane": per_lane,
            "containers_by_lane": self.containers_by_lane,
        }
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
            "policies": list(self.policies),
            "max_lanes": MAX_LIVE_LANES,
            "methods": self.methods,
            "start_hour": self.start_hour,
            "start_step": self.start_step,
            "step_real_s": self.step_real_s,
            "minutes": self.runs[0].sim.k,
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
            "containers_by_lane": self.containers_by_lane,
            "pre_load": pre_load,
            "history": self.history,
            "saved_runs": comparable,
            "last_attack": self.last_attack,
        }
