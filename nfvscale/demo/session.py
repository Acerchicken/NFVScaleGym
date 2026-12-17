"""Một phiên demo: cùng một ngày, cùng tải, chạy từng bước cho nhiều policy (mặc định hpa và fcast:tft_q).

Không bơm thêm tải (hệ số 1) thì kết quả trùng với lệnh evaluate, seed 0.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from nfvscale.demo.live import LiveForecaster
from nfvscale.env.episode import LOOKBACK, EpisodeRun, ScenarioData
from nfvscale.policies import make_policy
from nfvscale.policies.forecast import ForecastPolicy
from nfvscale.scenario import Scenario

MULT_RANGE = (0.2, 4.0)   # hệ số tải người xem được phép bơm


class DemoSession:
    def __init__(self, scn: Scenario, series_id: str, day: str, policies: tuple[str, str] = ("hpa", "fcast:tft_q"),
                 start_hour: int = 6):
        self.scn = replace(scn, train_series=[series_id], unseen_series=[])
        self._real_day = ScenarioData(self.scn).day(series_id, day)
        d = self._real_day
        if d.start < LOOKBACK or d.start + d.steps > len(d.series.load):
            raise ValueError(f"Ngày {day} nằm ngoài dữ liệu của {series_id}")
        self.policies, self.start_step = policies, int(start_hour * 3600 // scn.step_s)
        self.intra = scn.make_intrastep()
        self.live: LiveForecaster | None = None
        self.reset()

    # ------------------------------------------------------------------ điều khiển
    def reset(self) -> None:
        """Về đầu ngày rồi chạy nhanh tới giờ bắt đầu."""
        s = self._real_day.series
        self.day = replace(self._real_day, series=replace(s, load=s.load.copy()))   # bơm tải chỉ sửa bản chép
        self.multipliers: dict[int, float] = {}
        self.runs, self.pols = [], []
        for spec in self.policies:
            pol = make_policy(spec)
            self._use_live_forecast(pol)
            run = EpisodeRun(self.scn, self.day, self.intra, seed=0)
            pol.reset(run)
            self.runs.append(run)
            self.pols.append(pol)
        if self.live is None:
            raise ValueError("Demo cần một policy dùng dự báo, ví dụ fcast:tft_q hoặc fcast:tft_q:p99+b90")
        self.live.reset(self.multipliers)
        self.history: list[dict] = []   # mọi bước đã chạy, để tải lại trang giữa chừng vẫn đủ
        for _ in range(self.start_step):
            self.step()

    def _use_live_forecast(self, pol) -> None:
        """Thay forecaster đọc cache bằng TFT tính trực tiếp. Policy có tùy chọn giảm dao động bọc policy gốc ở .inner."""
        inner = getattr(pol, "inner", pol)
        if not isinstance(inner, ForecastPolicy):
            return
        if self.live is None:
            self.live = LiveForecaster(self.scn, inner.model, self._real_day.series.series_id)
        elif self.live.name != inner.model:
            raise ValueError("Demo chỉ nhận một model dự báo cho mỗi phiên")
        inner.f = self.live
        if inner is not pol:
            pol.filter.f = self.live

    @property
    def t(self) -> int:
        return self.runs[0].t

    @property
    def done(self) -> bool:
        return self.runs[0].done

    # ------------------------------------------------------------------ một bước
    def step(self, multiplier: float = 1.0) -> dict:
        """Chạy bước kế tiếp với tải thật x multiplier cho mọi policy."""
        m = float(np.clip(multiplier, *MULT_RANGE))
        t, s = self.t, self.day.series
        forecast = self.live.quantiles(self.runs[0])
        targets = [int(pol.act(run)) for pol, run in zip(self.pols, self.runs)]   # quyết định trước khi tải của bước tới
        s.load[self.day.start + t] = self._real_day.series.load[self.day.start + t] * m
        self.multipliers[t] = m
        out = []
        for run, target in zip(self.runs, targets):
            run.step(target=target)
            out.append(self._lane(run))
        self.history.append({
            "t": t, "time": f"{self.day.day + pd.Timedelta(seconds=t * self.scn.step_s):%H:%M}", "mult": m,
            "lam": float(s.load[self.day.start + t]), "need": int(self.runs[0].c_star()[t]),
            "forecast": {"p50": forecast[:, 1].tolist(), "p90": forecast[:, 2].tolist()},
            "lanes": out, "done": self.done,
        })
        return self.history[-1]

    def _lane(self, run: EpisodeRun) -> dict:
        r, m, res = run.results[-1], run.sim.minutes, run.results
        rho = np.asarray(m["rho"], dtype=float)
        prev = res[-2].target if len(res) > 1 else run.c_initial
        arrived = sum(x.arrived for x in res)
        return {
            "target": r.target, "change": r.target - prev, "ready": int(m["ready"]),
            "startup_s": [round(float(x)) for x in m["startup_s"]],
            "minutes": {"rho": [min(float(x), 9.99) for x in rho],
                        "p95_ms": [float(x) if np.isfinite(x) else None for x in m["p95_ms"]],
                        "drop": [float(x) for x in m["drop"]], "viol": [bool(x) for x in m["viol"]]},
            "total": {"sla_ok": 1.0 - float(np.mean([x.V for x in res])),
                      "inst_hours": float(sum(x.inst_hours for x in res)),
                      "loss": float(sum(x.dropped for x in res) / arrived) if arrived else 0.0,
                      "scales": int(sum(x.added > 0 or x.removed > 0 for x in res))},
        }

    def info(self) -> dict:
        p, s = self.scn.profile, self.day.series
        return {"scenario": self.scn.name, "series": s.series_id, "day": str(self.day.day.date()),
                "policies": list(self.policies), "mu": p.capacity, "sla_ms": p.sla_p95_ms, "rho_sla": p.rho_sla,
                "c_min": s.c_min, "c_max": s.c_max, "steps": self.day.steps, "minutes": self.runs[0].sim.k,
                "model": self.live.name, "mult_range": MULT_RANGE, "history": self.history}

