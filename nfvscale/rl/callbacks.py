"""Callback của Stable-Baselines3 dùng lúc train: chấm val định kỳ và cập nhật Lagrange.

File này cần stable-baselines3, nên train.py chỉ import nó khi thật sự train.
"""
from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from nfvscale.rl.config import TrainConfig
from nfvscale.rl.spec import RLSpec


class ValCallback(BaseCallback):
    """Chấm val định kỳ, giữ checkpoint tốt nhất, ghi reward từng episode train."""

    def __init__(self, evaluate, every: int, out: Path, spec: RLSpec, cfg: TrainConfig, log):
        super().__init__()
        self.evaluate, self.every, self.out, self.spec, self.cfg, self.log = evaluate, every, out, spec, cfg, log
        self.next_eval, self.best, self.best_step = every, None, 0
        self.val_rows: list[dict] = []
        self.episodes: list[tuple[int, float]] = []
        self.t0 = time.time()

    def _on_training_start(self) -> None:
        self._validate()   # điểm của policy chưa học gì, làm mốc

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self.episodes.append((self.num_timesteps, float(info["episode"]["r"])))
        if self.num_timesteps >= self.next_eval:
            self._validate()
            self.next_eval += self.every
        return True

    def _on_training_end(self) -> None:
        if not self.val_rows or self.val_rows[-1]["timesteps"] != self.num_timesteps:
            self._validate()

    def _validate(self) -> None:
        r = self.evaluate(self.model)
        score = r.score(self.spec.lagrangian, self.cfg.v_max)
        better = self.best is None or score > self.best
        if better:
            self.best, self.best_step = score, self.num_timesteps
            self.model.save(self.out / "model_best.zip")
        row = {"timesteps": self.num_timesteps, **asdict(r), "best": better,
               "seconds": round(time.time() - self.t0)}
        self.val_rows.append(row)
        for k, v in asdict(r).items():
            self.logger.record(f"val/{k}", v)
        self.logger.dump(self.num_timesteps)
        self.log(f"    {self.num_timesteps:>9,} bước  val: V {r.violation:6.2%}  {r.inst_hours:7.2f} instance-hours"
                 f"  reward {r.reward:8.2f}{'  (tốt nhất)' if better else ''}  [{row['seconds']} s]")


class LagrangeCallback(BaseCallback):
    """ppo_lag: cập nhật weight của V sau mỗi rollout (CT13)."""

    def __init__(self, beta: float, eta: float, v_max: float):
        super().__init__()
        self.beta, self.eta, self.v_max, self._v = beta, eta, v_max, []

    def _on_step(self) -> bool:
        self._v += [info["V"] for info in self.locals.get("infos", []) if "V" in info]
        return True

    def _on_rollout_end(self) -> None:
        if not self._v:
            return
        v_bar = float(np.mean(self._v))
        self.beta = max(0.0, self.beta + self.eta * (v_bar - self.v_max))
        self.training_env.env_method("set_violation_weight", self.beta)
        self.logger.record("lagrange/beta", self.beta)
        self.logger.record("lagrange/V_rollout", v_bar)
        self._v = []
