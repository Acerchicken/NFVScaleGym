"""Chấm điểm policy trên val set để chọn checkpoint, và kiểm tra hội tụ."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from nfvscale.env.episode import ScenarioData
from nfvscale.env.observation import RewardWeights, episode_reward
from nfvscale.eval.run import episode_row, run_episode
from nfvscale.policies import make_policy
from nfvscale.rl.config import TrainConfig
from nfvscale.rl.spec import RLSpec
from nfvscale.scenario import Scenario

CONVERGE_TOL = 0.05   # "đi ngang": reward trung bình 10 % episode cuối lệch 10 % trước đó không quá 5 %


@dataclass
class ValResult:
    violation: float
    inst_hours: float
    reward: float

    def score(self, lagrangian: bool, v_max: float) -> tuple:
        """Điểm để chọn checkpoint (lớn hơn là tốt hơn). Thường: reward. ppo_lag: trong các checkpoint có
        V ≤ V_max thì lấy cái rẻ nhất; chưa có cái nào đạt thì lấy cái vi phạm ít nhất."""
        if not lagrangian:
            return (self.reward,)
        ok = self.violation <= v_max
        return (ok, -self.inst_hours if ok else -self.violation)


def val_days(data: ScenarioData, per_series: int) -> list:
    """per_series ngày của val set cho mỗi institution, rải đều trong tập (cố định, để mọi checkpoint chấm như nhau)."""
    by_sid: dict[str, list] = {}
    for d in data.days("val"):
        by_sid.setdefault(d.series.series_id, []).append(d)
    out = []
    for days in by_sid.values():
        idx = np.unique(np.linspace(0, len(days) - 1, per_series).round().astype(int))
        out += [days[i] for i in idx]
    return out


def score_policy(scn: Scenario, days: list, policy, weights: RewardWeights, seed: int = 0, intra=None) -> ValResult:
    intra = intra or scn.make_intrastep()
    rows, rewards = [], []
    for dd in days:
        run = run_episode(scn, dd, policy, intra, seed)
        rows.append(episode_row(run, policy.name, seed))
        rewards.append(episode_reward(run, weights))
    df = pd.DataFrame(rows)
    return ValResult(float(df["violation_rate"].mean()), float(df["inst_hours"].mean()), float(np.mean(rewards)))


def converged(rewards: np.ndarray) -> dict:
    """Điều kiện hội tụ (bước 6): reward episode tăng rồi đi ngang.
    tăng:      trung bình 20 % episode cuối > trung bình 20 % episode đầu
    đi ngang:  trung bình 10 % cuối lệch trung bình 10 % trước đó không quá 5 %"""
    n = len(rewards)
    if n < 20:
        return {"converged": False, "reason": f"quá ít episode ({n})"}
    k = n // 10
    first, last2 = rewards[:2 * k].mean(), rewards[-2 * k:].mean()
    last, prev = rewards[-k:].mean(), rewards[-2 * k:-k].mean()
    rose = last2 > first
    flat = abs(last - prev) <= CONVERGE_TOL * abs(last)
    return {"converged": bool(rose and flat), "rose": bool(rose), "flat": bool(flat),
            "reward_first20": float(first), "reward_last10": float(last), "reward_prev10": float(prev)}


def write_reference(scn: Scenario, spec: RLSpec, cfg: TrainConfig) -> dict:
    """Điểm của threshold và hpa trên đúng tập ngày val dùng để chọn checkpoint."""
    data = ScenarioData(scn, "train")
    days = val_days(data, cfg.val_days)
    ref = {}
    for name in ("threshold", "hpa"):
        ref[name] = asdict(score_policy(scn, days, make_policy(name), cfg.weights))
    ref["val_days"] = len(days)
    (spec.run_dir(scn.name) / "reference.json").write_text(json.dumps(ref, indent=1), encoding="utf-8")
    return ref
