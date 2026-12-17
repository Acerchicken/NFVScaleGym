"""Một phiên demo: cùng một ngày, cùng tải, chạy từng bước cho nhiều policy (mặc định hpa và PPO-Lag-Margin).

Không bơm thêm tải (hệ số 1) thì kết quả trùng với lệnh evaluate, seed 0.
"""
from __future__ import annotations

import re
from dataclasses import replace

import numpy as np
import pandas as pd

from nfvscale.demo.live import LiveForecaster
from nfvscale.env.episode import LOOKBACK, DayData, EpisodeRun, ScenarioData
from nfvscale.env.observation import ACTIONS, MARGINS
from nfvscale.forecast.neural_common import load_model
from nfvscale.policies import Policy, make_policy
from nfvscale.policies.forecast import ForecastPolicy
from nfvscale.policies.rl import RLPolicy
from nfvscale.policies.static import Static
from nfvscale.rl.spec import RLSpec, is_rl
from nfvscale.scenario import Scenario

MULT_RANGE = (0.2, 4.0)   # hệ số tải người xem được phép bơm
MAX_LANES = 6             # số phương pháp xem cùng lúc
DEFAULT_MODEL = "tft_q"   # vẽ dự báo của model này khi cả hai policy không dùng dự báo

METHODS = {   # phương pháp chọn được trên màn hình, tên như trong khóa luận
    "static": "Static",
    "threshold": "Threshold",
    "hpa": "HPA",
    "fcast:tft_q": "Forecast-P90",
    "fcast:tft_q+b90": "Forecast-P90-Burst",
    "fcast:tft_q+o1": "Forecast-P90 + Look-ahead",
    "fcast:tft_q:p99+b90": "Forecast-P99-Burst",
    "ppo:fcast:tft_q@margin": "PPO-Margin",
    "ppo:fcast:tft_q@margin+o1": "PPO-Margin + Look-ahead",
    "ppo:fcast:tft_q@margin_mem_o1": "PPO-Margin-Memory",
    "ppo_lag:fcast:tft_q@margin": "PPO-Lag-Margin",
    "ppo_lag:fcast:tft_q@margin+db": "PPO-Lag-Margin + Deadband",
}

# Nhóm cỡ theo số instance cần lúc cao điểm (P99 của tải train). Mốc khớp cách chọn institution unseen trong
# configs/scenarios/A_fw_cesnet.yaml: 2 nhỏ, 2 vừa, 1 lớn. Khác size_class của TFT (chia theo 224 institution).
SMALL_PEAK, MEDIUM_PEAK = 3, 12


def size_group(peak: int) -> str:
    return "small" if peak <= SMALL_PEAK else "medium" if peak <= MEDIUM_PEAK else "large"


class DemoSession:
    def __init__(self, scn: Scenario, series_id: str, day: str,
                 policies: tuple[str, ...] = ("hpa", "ppo_lag:fcast:tft_q@margin"), start_hour: int = 6):
        self.full_scn, self.day_name = scn, ""
        self.start_step = int(start_hour * 3600 // scn.step_s)
        self.intra = scn.make_intrastep()
        self._nets: dict[str, tuple] = {}                   # model dự báo đã nạp
        self._pols: dict[tuple[int, str], Policy] = {}      # policy đã nạp, theo (làn, tên)
        self.methods = {k: v for k, v in METHODS.items() if self._trained(k)}
        unseen = set(scn.unseen_series)
        data = ScenarioData(scn, "all")
        self.test_days: dict[str, list[DayData]] = {}       # ngày test đủ dữ liệu của từng institution
        for d in data.days("test"):
            self.test_days.setdefault(d.series.series_id, []).append(d)
        self.institutions = [{"id": k, "peak": v.c_static, "size": size_group(v.c_static), "unseen": k in unseen}
                             for k, v in data.series.items()]
        self.institutions.sort(key=lambda x: (-x["peak"], x["id"]))
        for spec in policies:
            self.methods.setdefault(spec, spec)
        self.live: LiveForecaster | None = None
        self.configure(series_id, policies, day)

    def _trained(self, spec: str) -> bool:
        base = spec.partition("+")[0]
        return not is_rl(base) or bool(RLSpec.parse(base).trained_seeds(self.full_scn.name))

    # ------------------------------------------------------------------ điều khiển
    def configure(self, series_id: str, policies: tuple[str, ...], day: str | None = None) -> None:
        """Chọn institution, các phương pháp (1 đến MAX_LANES) và ngày (None: giữ ngày đang xem). Chỉ đổi phương pháp thì giữ nguyên thời điểm và tải
        đã bơm: mọi phương pháp được chạy lại từ 00:00 tới bước hiện tại trên cùng tải đó. Đổi institution hoặc
        ngày thì về giờ bắt đầu. Chọn sai thì phiên đang chạy không đổi."""
        policies = tuple(policies)
        day = str(pd.Timestamp(day).date()) if day else self.day_name
        if series_id not in self.full_scn.all_series:
            raise ValueError(f"Không có institution {series_id}")
        if not 1 <= len(policies) <= MAX_LANES or any(p not in self.methods for p in policies):
            raise ValueError(f"Cần 1 đến {MAX_LANES} phương pháp trong danh sách: {', '.join(self.methods)}")
        models = {self._forecast_model(p) for p in policies} - {None}
        if len(models) > 1:
            raise ValueError("Demo chỉ nhận một model dự báo cho mỗi phiên")
        model = models.pop() if models else DEFAULT_MODEL
        same_live = self.live is not None and (self.live.sid, self.live.name) == (series_id, model)
        if same_live and day == self.day_name:
            self.policies = policies
            return self.reset(keep=True)
        scn = replace(self.full_scn, train_series=[series_id], unseen_series=[])
        d = ScenarioData(scn).day(series_id, day)
        if model not in self._nets:
            self._nets[model] = load_model(scn, model)
        if not self._enough_data(d, int(self._nets[model][3]["H"])):
            raise ValueError(f"Ngày {day} nằm ngoài dữ liệu của {series_id}")
        if not same_live:
            self.live = LiveForecaster(scn, model, series_id, self._nets[model])
        self.day_name, self.scn, self._real_day, self.policies = day, scn, d, policies
        self.reset()

    @staticmethod
    def _enough_data(d: DayData, horizon: int) -> bool:
        """Bước cuối ngày vẫn phải có đủ horizon bước phía sau, vì TFT cần lịch của các bước đó."""
        return d.start >= LOOKBACK and d.start + d.steps + horizon <= len(d.series.load)

    @staticmethod
    def _forecast_model(spec: str) -> str | None:
        """'ppo_lag:fcast:tft_q@margin+db' -> 'tft_q'; 'hpa' -> None."""
        m = re.search(r"fcast:([^:@+]+)", spec)
        return m.group(1) if m else None

    def reset(self, keep: bool = False) -> None:
        """Về đầu ngày rồi chạy nhanh tới giờ bắt đầu. keep: chạy lại tới bước hiện tại với đúng tải đã bơm."""
        mults = [h["mult"] for h in self.history] if keep else [1.0] * self.start_step
        s = self._real_day.series
        self.day = replace(self._real_day, series=replace(s, load=s.load.copy()))   # bơm tải chỉ sửa bản chép
        self.multipliers: dict[int, float] = {}
        self.runs, self.pols = [], []
        for i, spec in enumerate(self.policies):
            pol = self._pols.setdefault((i, spec), make_policy(spec))
            self._use_live_forecast(pol)
            run = EpisodeRun(self.scn, self.day, self.intra, seed=0)
            pol.reset(run)
            self.runs.append(run)
            self.pols.append(pol)
        self.live.reset(self.multipliers, keep_cache=keep)
        self.history: list[dict] = []   # mọi bước đã chạy, để tải lại trang giữa chừng vẫn đủ
        for m in mults:
            self.step(m)

    def _use_live_forecast(self, pol) -> None:
        """Thay forecaster đọc cache bằng TFT tính trực tiếp. Bộ lọc giảm dao động bọc policy gốc ở .inner."""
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

    # ------------------------------------------------------------------ một bước
    def step(self, multiplier: float = 1.0) -> dict:
        """Chạy bước kế tiếp với tải thật x multiplier cho mọi policy."""
        m = float(np.clip(multiplier, *MULT_RANGE))
        t, s = self.t, self.day.series
        forecast = self.live.quantiles(self.runs[0])
        targets, reasons = [], []
        for pol, run in zip(self.pols, self.runs):   # quyết định trước khi tải của bước này tới
            targets.append(int(pol.act(run)))
            reasons.append(self._reason(pol, run))
        s.load[self.day.start + t] = self._real_day.series.load[self.day.start + t] * m
        self.multipliers[t] = m
        out = []
        for run, target, reason in zip(self.runs, targets, reasons):
            run.step(target=target)
            out.append(self._lane(run) | {"reason": reason})
        self.history.append({
            "t": t, "time": f"{self.day.day + pd.Timedelta(seconds=t * self.scn.step_s):%H:%M}", "mult": m,
            "lam": float(s.load[self.day.start + t]), "need": int(self.runs[0].c_star()[t]),
            "forecast": {"p10": forecast[:, 0].tolist(), "p50": forecast[:, 1].tolist(), "p90": forecast[:, 2].tolist()},
            "lanes": out, "done": self.done,
        })
        return self.history[-1]

    def _reason(self, pol, run) -> dict:
        """Các số dẫn tới quyết định vừa rồi, để màn hình giải thích từng bước."""
        inner = getattr(pol, "inner", pol)
        if isinstance(inner, ForecastPolicy):
            return {"kind": "forecast", "quantile": inner.q,
                    "load": float(np.nanmax(inner.quantile_path(run, inner.lead + 1)))}
        if isinstance(inner, RLPolicy):
            m = inner.current
            if m.cfg.action == "margin":
                return {"kind": "margin", "load": m.amap.reference_load(run), "margin": float(MARGINS[m.last_action])}
            return {"kind": "delta", "delta": int(ACTIONS[m.last_action])}
        if isinstance(inner, Static):
            return {"kind": "static"}
        return {"kind": "rho", "rho": min(float(run.results[-1].rho), 9.99) if run.results else None}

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
                "policies": list(self.policies), "methods": self.methods, "max_lanes": MAX_LANES,
                "institutions": self.institutions,
                "days": sorted({self.day_name, *(str(d.day.date()) for d in self.test_days.get(s.series_id, [])
                                                 if self._enough_data(d, self.live.H))}),
                "mu": p.capacity, "sla_ms": p.sla_p95_ms, "rho_sla": p.rho_sla,
                "c_min": s.c_min, "c_max": s.c_max, "steps": self.day.steps, "minutes": self.runs[0].sim.k,
                "model": self.live.name, "mult_range": MULT_RANGE, "history": self.history}

