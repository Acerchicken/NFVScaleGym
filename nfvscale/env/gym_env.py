"""Môi trường Gymnasium cho bài toán co giãn ngang một VNF (mục 6 của kế hoạch).

Mỗi bước: agent nhìn vector quan sát, chọn thêm/bớt instance, simulator chạy hết bước và trả reward.
Một episode là một ngày (144 bước ở scenario A).

Quan sát (mọi lượng tải chia cho mu để thành "số instance tương đương", rồi chia tiếp cho c_max):
  tải 6 bước gần nhất | số instance đang phục vụ, đang khởi động | utilization, V, tỉ lệ packet loss của bước trước |
  lịch: sin/cos giờ trong ngày, sin/cos thứ trong tuần (bật/tắt) | P50, P90 dự báo H bước tới (bật/tắt)
Hành động: Discrete(5) -> thêm -2, -1, 0, +1, +2 instance.
Reward: r = -[w_v x V + w_c x c / c_max + w_s x |a|]
  V     tỉ lệ phút vi phạm SLA trong bước (0..1)
  c     số instance bị tính tiền trong bước (kể cả đang khởi động, đang rút)
  |a|   độ lớn thay đổi
  Ví dụ V = 0,2; c = 10; c_max = 40; a = +1, weight 10; 1; 0,05: r = -(2 + 0,25 + 0,05) = -2,30.
"""
from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from nfvscale.env.episode import EpisodeRun, ScenarioData
from nfvscale.forecast import Forecaster, make_forecaster
from nfvscale.scenario import Scenario, load_scenario

ACTIONS = np.array([-2, -1, 0, 1, 2])
N_RECENT = 6


@dataclass
class RewardWeights:
    w_v: float = 10.0
    w_c: float = 1.0
    w_s: float = 0.05


class NFVScaleEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, scenario: str | Scenario = "A_fw_cesnet", split: str = "train", series: str = "train",
                 mode: str = "train", calendar: bool = True, forecast: str | Forecaster | None = None,
                 horizon: int = 3, weights: RewardWeights | None = None,
                 mu_range: tuple[float, float] = (0.85, 1.15), startup_range: tuple[float, float] = (0.25, 4.0),
                 data: ScenarioData | None = None):
        super().__init__()
        self.scn = load_scenario(scenario) if isinstance(scenario, str) else scenario
        self.data = data or ScenarioData(self.scn, series)
        self.days = self.data.days(split)
        if not self.days:
            raise ValueError(f"Không có ngày nào dùng được trong tập {split}")
        self.mode, self.calendar, self.H = mode, calendar, int(horizon)
        self.forecaster = make_forecaster(forecast) if isinstance(forecast, (str, type(None))) else forecast
        self.w = weights or RewardWeights()
        self.mu_range, self.startup_range = mu_range, startup_range
        self.intra = self.scn.make_intrastep()
        n = N_RECENT + 2 + 3 + (4 if calendar else 0) + (2 * self.H if self.forecaster else 0)
        self.observation_space = spaces.Box(low=-1.0, high=10.0, shape=(n,), dtype=np.float32)
        self.action_space = spaces.Discrete(len(ACTIONS))
        self.run: EpisodeRun | None = None

    # ------------------------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        if "series" in options and "day" in options:
            dd = self.data.day(options["series"], options["day"])
        else:
            dd = self.days[int(self.np_random.integers(len(self.days)))]
        ep_seed = int(options.get("seed", self.np_random.integers(2**31 - 1)))
        mu_s = st_s = 1.0
        if self.mode == "train":  # domain randomization: không để policy học thuộc một con số
            mu_s = float(self.np_random.uniform(*self.mu_range))
            lo, hi = np.log(self.startup_range)
            st_s = float(np.exp(self.np_random.uniform(lo, hi)))
        self.run = EpisodeRun(self.scn, dd, self.intra, seed=ep_seed, mu_scale=mu_s, startup_scale=st_s)
        return self._obs(), self._info(None)

    def step(self, action):
        a = int(ACTIONS[int(action)])
        r = self.run.step(delta=a)
        c_max = self.run.data.series.c_max
        billed = r.inst_hours * 3600.0 / self.scn.step_s
        reward = -(self.w.w_v * r.V + self.w.w_c * billed / c_max + self.w.w_s * abs(a))
        return self._obs(), float(reward), self.run.done, False, self._info(r)

    # ------------------------------------------------------------------
    def _obs(self) -> np.ndarray:
        run, p = self.run, self.scn.profile
        c_max, mu = run.data.series.c_max, p.capacity
        t = run.t
        recent = run.data.window(t - N_RECENT, t) / mu / c_max
        last = run.results[-1] if run.results else None
        parts = [recent, [run.sim.ready / c_max, len(run.sim.pending) / c_max],
                 [min(last.rho, 2.0) if last else 0.0, last.V if last else 0.0, last.drop if last else 0.0]]
        if self.calendar:
            ts = run.data.day + np.timedelta64(int(min(t, run.data.steps - 1) * self.scn.step_s), "s")
            h = (ts.hour * 3600 + ts.minute * 60) / 86400.0
            wd = ts.day_of_week / 7.0
            parts.append([np.sin(2 * np.pi * h), np.cos(2 * np.pi * h), np.sin(2 * np.pi * wd), np.cos(2 * np.pi * wd)])
        if self.forecaster:
            p50, p90 = self.forecaster.predict(run, self.H)
            parts += [np.asarray(p50) / mu / c_max, np.asarray(p90) / mu / c_max]
        x = np.concatenate([np.asarray(v, dtype=float).ravel() for v in parts])
        return np.clip(np.nan_to_num(x, nan=0.0, posinf=10.0), -1.0, 10.0).astype(np.float32)

    def _info(self, r) -> dict:
        info = {"series": self.run.data.series.series_id, "day": str(self.run.data.day.date()), "t": self.run.t,
                "c_max": self.run.data.series.c_max}
        if r is not None:
            info.update(r.as_dict())
        return info
