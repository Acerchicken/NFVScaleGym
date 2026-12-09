"""Môi trường Gymnasium cho bài toán co giãn ngang một VNF (mục 6 của kế hoạch).

Mỗi bước: agent nhìn vector quan sát, chọn thêm/bớt instance, simulator chạy hết bước và trả reward.
Một episode là một ngày (144 bước ở scenario A). Quan sát và reward: xem observation.py.
Hành động: action = "delta" (Discrete(5): thêm -2..+2 instance) hoặc "margin" (Discrete(7): chọn hệ số an toàn),
xem observation.py.

mode = "train": mỗi episode bốc ngẫu nhiên một ngày của tập, và đổi ngẫu nhiên năng lực instance (mu x 0,85-1,15)
và startup time (x 0,25-4) để policy không học thuộc một con số (domain randomization).
mode = "eval": giữ nguyên các tham số của scenario.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from nfvscale.env.episode import EpisodeRun, ScenarioData
from nfvscale.env.observation import (ACTIONS, OBS_HIGH, OBS_LOW, N_RECENT, ActionMap, ObsConfig, RewardWeights,
                                      observe, step_reward)
from nfvscale.forecast import Forecaster, make_forecaster
from nfvscale.scenario import Scenario, load_scenario

__all__ = ["NFVScaleEnv", "RewardWeights", "ObsConfig", "ACTIONS", "N_RECENT"]


class NFVScaleEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, scenario: str | Scenario = "A_fw_cesnet", split: str = "train", series: str = "train",
                 mode: str = "train", calendar: bool = True, forecast: str | Forecaster | None = None,
                 horizon: int = 3, action: str = "delta", weights: RewardWeights | None = None,
                 mu_range: tuple[float, float] = (0.85, 1.15), startup_range: tuple[float, float] = (0.25, 4.0),
                 data: ScenarioData | None = None, memory: bool = False, stabilize: str = ""):
        super().__init__()
        self.scn = load_scenario(scenario) if isinstance(scenario, str) else scenario
        self.data = data or ScenarioData(self.scn, series)
        self.days = self.data.days(split)
        if not self.days:
            raise ValueError(f"Không có ngày nào dùng được trong tập {split}")
        self.mode = mode
        self.forecaster = make_forecaster(forecast) if isinstance(forecast, (str, type(None))) else forecast
        self.obs_cfg = ObsConfig(calendar, self.forecaster.name if self.forecaster else None, int(horizon), action,
                                 bool(memory), stabilize or "")
        self.amap = ActionMap(self.obs_cfg, self.forecaster)
        self.w = weights or RewardWeights()
        self.mu_range, self.startup_range = mu_range, startup_range
        self.intra = self.scn.make_intrastep()
        self.observation_space = spaces.Box(low=OBS_LOW, high=OBS_HIGH, shape=(self.obs_cfg.size,), dtype=np.float32)
        self.action_space = spaces.Discrete(self.obs_cfg.n_actions)
        self.run: EpisodeRun | None = None

    @property
    def H(self) -> int:
        return self.obs_cfg.horizon

    def set_violation_weight(self, w_v: float) -> None:
        """ppo_lag đổi weight của V trong lúc train (cập nhật Lagrange, CT13)."""
        self.w.w_v = float(w_v)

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
        if self.mode == "train":
            mu_s = float(self.np_random.uniform(*self.mu_range))
            lo, hi = np.log(self.startup_range)
            st_s = float(np.exp(self.np_random.uniform(lo, hi)))
        self.run = EpisodeRun(self.scn, dd, self.intra, seed=ep_seed, mu_scale=mu_s, startup_scale=st_s)
        self.amap.reset(self.run)
        return self._obs(), self._info(None)

    def step(self, action):
        prev = self.run.sim.c_total
        r = self.run.step(target=self.amap.target(self.run, action))
        reward = step_reward(r, prev, self.run.data.series.c_max, self.scn.step_s, self.w)
        return self._obs(), float(reward), self.run.done, False, self._info(r)

    # ------------------------------------------------------------------
    def _obs(self) -> np.ndarray:
        return observe(self.run, self.obs_cfg, self.forecaster)

    def _info(self, r) -> dict:
        info = {"series": self.run.data.series.series_id, "day": str(self.run.data.day.date()), "t": self.run.t,
                "c_max": self.run.data.series.c_max}
        if r is not None:
            info.update(r.as_dict())
        return info
