"""Dữ liệu theo ngày và một episode (episode), dùng chung cho môi trường Gym và lệnh evaluate.

Dùng chung để PPO (qua Gym) và các baseline (qua evaluate) gặp đúng cùng tải, cùng intra-step fluctuation
và cùng startup time khi cùng seed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from nfvscale.scenario import Scenario, instance_bounds, read_series, series_load
from nfvscale.sim import queueing as Q
from nfvscale.sim.engine import Simulator, StepResult
from nfvscale.sim.intrastep import IntraStep

MAX_FILLED = 0.2   # bỏ ngày có hơn 20 % ô thiếu đã phải điền
LOOKBACK = 144     # số bước quá khứ đi kèm mỗi ngày (cho quan sát và forecaster)
LOOKAHEAD = 12     # số bước tương lai sau cuối ngày (cho oracle và perfect forecast)


@dataclass
class SeriesInfo:
    series_id: str
    load: np.ndarray            # toàn bộ chuỗi trên lưới đều (đã điền ô thiếu)
    filled: np.ndarray          # True = ô thiếu đã điền
    t0: pd.Timestamp            # thời điểm của phần tử đầu
    c_min: int
    c_max: int
    c_static: int               # số instance cần ở P99 train set (policy static)


@dataclass
class DayData:
    series: SeriesInfo
    day: pd.Timestamp           # 00:00 UTC của ngày
    start: int                  # chỉ số bước đầu ngày trong series.load
    steps: int                  # số bước trong ngày (144 ở scenario A)

    @property
    def lam(self) -> np.ndarray:
        return self.series.load[self.start:self.start + self.steps]

    def window(self, a: int, b: int) -> np.ndarray:
        """Tải từ bước a đến trước bước b, tính theo chỉ số trong ngày (âm = trước ngày). Ngoài dữ liệu thì lặp giá trị biên."""
        x = self.series.load
        idx = np.clip(np.arange(self.start + a, self.start + b), 0, len(x) - 1)
        return x[idx]

    @property
    def filled_frac(self) -> float:
        return float(self.series.filled[self.start:self.start + self.steps].mean())

    @property
    def key(self) -> str:
        return f"{self.series.series_id}@{self.day:%Y-%m-%d}"


class ScenarioData:
    """Nạp các chuỗi của một scenario một lần, rồi cắt ra từng ngày."""

    def __init__(self, scn: Scenario, which: str = "train"):
        self.scn = scn
        ids = {"train": scn.train_series, "unseen": scn.unseen_series, "all": scn.all_series}[which]
        if not ids:
            raise ValueError(f"Scenario {scn.name} không có institution nào ở nhóm '{which}'")
        df = read_series(scn.dataset, ids)
        self.series: dict[str, SeriesInfo] = {}
        p = scn.profile
        for sid in ids:
            if not (df["series_id"] == sid).any():
                continue
            full = series_load(scn, sid, None, df)
            full = full.reindex(pd.date_range(full.index.min(), full.index.max(), freq=f"{scn.step_s}s"))
            train = series_load(scn, sid, "train", df)["load"]
            c_min, c_max = instance_bounds(scn, train)
            p99 = float(np.nanpercentile(train.to_numpy(float), 99))
            c_static = int(np.clip(Q.c_need(p99, p.capacity, p.rho_sla), c_min, c_max))
            self.series[sid] = SeriesInfo(sid, full["load"].fillna(0.0).to_numpy(float),
                                          full["filled"].fillna(True).to_numpy(bool), full.index[0],
                                          c_min, c_max, c_static)
        if not self.series:
            raise FileNotFoundError(f"Không thấy institution nào của {scn.name} trong bảng chuẩn {scn.dataset}")

    @property
    def steps_per_day(self) -> int:
        return int(86400 // self.scn.step_s)

    def day(self, sid: str, day) -> DayData:
        s = self.series[sid]
        day = pd.Timestamp(day).tz_localize("UTC") if pd.Timestamp(day).tzinfo is None else pd.Timestamp(day)
        start = int(round((day - s.t0).total_seconds() / self.scn.step_s))
        return DayData(s, day, start, self.steps_per_day)

    def days(self, split: str, max_filled: float = MAX_FILLED) -> list[DayData]:
        """Mọi ngày trọn vẹn trong tập (train/val/test) của mọi institution đã nạp, bỏ ngày thiếu nhiều."""
        a, b = self.scn.split[split]
        out = []
        for sid, s in self.series.items():
            for d in pd.date_range(a.normalize(), b, freq="D", inclusive="left"):
                dd = self.day(sid, d)
                if dd.start < 0 or dd.start + dd.steps > len(s.load):
                    continue
                if dd.filled_frac <= max_filled:
                    out.append(dd)
        return out


@dataclass
class EpisodeRun:
    """Một ngày chạy trên simulator. Intra-step fluctuation được bốc sẵn cho cả ngày từ seed và (institution, ngày),
    nên mọi policy chạy cùng seed gặp cùng một chuỗi g."""
    scn: Scenario
    data: DayData
    intra: IntraStep
    seed: int = 0
    mu_scale: float = 1.0
    startup_scale: float = 1.0
    c0: int | None = None
    results: list[StepResult] = field(default_factory=list)

    def __post_init__(self):
        p, s = self.scn.profile, self.data.series
        ss = np.random.SeedSequence([self.seed, _stable_hash(self.data.key)])
        s_sim, s_g = ss.spawn(2)
        k = max(1, self.scn.step_s // 60)
        rng_g = np.random.default_rng(s_g)
        self.G = np.stack([self.intra.sample(rng_g) for _ in range(self.data.steps)]) if self.intra.enabled \
            else np.ones((self.data.steps, k))
        # scn.mu_scale: năng lực thật khác năng lực ghi trong profile (TN6), policy không biết
        self.sim = Simulator(p, self.scn.step_s, self.intra, s.c_min, s.c_max,
                             mu_scale=self.mu_scale * self.scn.mu_scale, startup_scale=self.startup_scale)
        c0 = self.c0 if self.c0 is not None else int(Q.c_need(self.data.lam[0], p.capacity, p.rho_sla))
        self.sim.reset(c0, seed=int(s_sim.generate_state(1)[0]))
        self.c_initial = self.sim.c_total
        self.t = 0

    @property
    def done(self) -> bool:
        return self.t >= self.data.steps

    def step(self, target: int | None = None, delta: int | None = None) -> StepResult:
        r = self.sim.step(self.data.lam[self.t], target=target, delta=delta, g=self.G[self.t])
        self.results.append(r)
        self.t += 1
        return r

    def c_star(self) -> np.ndarray:
        """Số instance thật sự cần ở mỗi bước (CT15): đủ cho phút đỉnh của bước với utilization rho_SLA."""
        p = self.scn.profile
        peak = self.data.lam * self.G.max(axis=1)
        return np.maximum(Q.c_need(peak, p.capacity, p.rho_sla), self.data.series.c_min)


def _stable_hash(s: str) -> int:
    """Băm cố định giữa các lần chạy (hash() của Python đổi theo mỗi lần chạy)."""
    h = 0
    for ch in s.encode("utf-8"):
        h = (h * 131 + ch) % 2_147_483_647
    return h


def lead_steps(scn: Scenario) -> int:
    """Số bước phải đặt trước để instance mới kịp sẵn sàng (theo p90 của startup time)."""
    return int(math.ceil(scn.profile.startup.p90_s / scn.step_s)) if scn.profile.startup.p90_s > 0 else 0
