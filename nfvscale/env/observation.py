"""Vector quan sát và reward của bài toán, dùng chung cho môi trường Gym (lúc train RL) và RLPolicy (lúc evaluate).

Để ở một chỗ để chắc chắn agent lúc đánh giá nhìn thấy đúng thứ nó đã nhìn lúc train.

Quan sát (mọi lượng tải chia cho mu để thành "số instance tương đương", rồi chia tiếp cho c_max):
  tải 6 bước gần nhất | số instance đang phục vụ, đang khởi động | utilization, V, packet loss của bước trước |
  calendar: sin/cos giờ trong ngày, sin/cos thứ trong tuần (bật/tắt) | P50, P90 dự báo H bước tới (bật/tắt)
Reward (CT13): r = -[w_v x V + w_c x c / c_max + w_s x |a|]
  V     tỉ lệ phút vi phạm SLA trong bước (0..1)
  c     số instance bị tính tiền trong bước (kể cả đang khởi động, đang rút)
  |a|   số instance thực sự thêm hoặc bớt (sau khi cắt về [c_min, c_max])
  Ví dụ V = 0,2; c = 10; c_max = 40; a = +1, weight 10; 1; 0,05: r = -(2 + 0,25 + 0,05) = -2,30.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

ACTIONS = np.array([-2, -1, 0, 1, 2])   # Discrete(5): action i thêm ACTIONS[i] instance
N_RECENT = 6
OBS_LOW, OBS_HIGH = -1.0, 10.0


@dataclass(frozen=True)
class ObsConfig:
    """Agent nhìn thấy gì. forecast = tên forecaster (None = không có dự báo), horizon = số bước dự báo đưa vào."""
    calendar: bool = True
    forecast: str | None = None
    horizon: int = 3

    @property
    def size(self) -> int:
        return N_RECENT + 2 + 3 + (4 if self.calendar else 0) + (2 * self.horizon if self.forecast else 0)

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class RewardWeights:
    w_v: float = 10.0
    w_c: float = 1.0
    w_s: float = 0.05

    def as_dict(self) -> dict:
        return asdict(self)


def observe(run, cfg: ObsConfig, forecaster=None) -> np.ndarray:
    """Vector quan sát ở đầu bước run.t (trước khi quyết định)."""
    p = run.scn.profile
    c_max, mu = run.data.series.c_max, p.capacity
    t = run.t
    recent = run.data.window(t - N_RECENT, t) / mu / c_max
    last = run.results[-1] if run.results else None
    parts = [recent, [run.sim.ready / c_max, len(run.sim.pending) / c_max],
             [min(last.rho, 2.0) if last else 0.0, last.V if last else 0.0, last.drop if last else 0.0]]
    if cfg.calendar:
        ts = run.data.day + np.timedelta64(int(min(t, run.data.steps - 1) * run.scn.step_s), "s")
        h = (ts.hour * 3600 + ts.minute * 60) / 86400.0
        wd = ts.day_of_week / 7.0
        parts.append([np.sin(2 * np.pi * h), np.cos(2 * np.pi * h), np.sin(2 * np.pi * wd), np.cos(2 * np.pi * wd)])
    if cfg.forecast:
        p50, p90 = forecaster.predict(run, cfg.horizon)
        parts += [np.asarray(p50) / mu / c_max, np.asarray(p90) / mu / c_max]
    x = np.concatenate([np.asarray(v, dtype=float).ravel() for v in parts])
    return np.clip(np.nan_to_num(x, nan=0.0, posinf=OBS_HIGH), OBS_LOW, OBS_HIGH).astype(np.float32)


def step_reward(r, prev_total: int, c_max: int, step_s: int, w: RewardWeights) -> float:
    """Reward của một bước (CT13). r là StepResult, prev_total là tổng số instance trước lệnh."""
    billed = r.inst_hours * 3600.0 / step_s
    return -(w.w_v * r.V + w.w_c * billed / c_max + w.w_s * abs(r.target - prev_total))


def episode_reward(run, w: RewardWeights) -> float:
    """Tổng reward của một ngày đã chạy xong (dùng để chấm checkpoint trên val set)."""
    c_max, step_s = run.data.series.c_max, run.scn.step_s
    prev = [run.c_initial] + [r.target for r in run.results[:-1]]
    return float(sum(step_reward(r, p, c_max, step_s, w) for r, p in zip(run.results, prev)))
