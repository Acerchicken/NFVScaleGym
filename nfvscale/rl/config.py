"""Cấu hình train RL: thuật toán, hyperparameter và TrainConfig."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

from nfvscale.env.observation import RewardWeights

# Tham số của từng thuật toán (gần mặc định của Stable-Baselines3). PPO: mỗi rollout 576 bước x 4 môi trường
# = 16 ngày, chia batch 288 bước (2 ngày).
HYPER = {
    "ppo": dict(n_steps=576, batch_size=288, n_epochs=10, learning_rate=3e-4, gamma=0.99, gae_lambda=0.95,
                clip_range=0.2, ent_coef=0.01, policy_kwargs=dict(net_arch=[64, 64])),
    "a2c": dict(n_steps=16, learning_rate=7e-4, gamma=0.99, gae_lambda=1.0, ent_coef=0.01,
                policy_kwargs=dict(net_arch=[64, 64])),
    "dqn": dict(buffer_size=200_000, learning_starts=10_000, batch_size=128, learning_rate=1e-4, gamma=0.99,
                train_freq=4, target_update_interval=2_000, exploration_fraction=0.2, exploration_final_eps=0.02,
                policy_kwargs=dict(net_arch=[64, 64])),
}


def algo_class(name: str):
    import torch
    from stable_baselines3 import A2C, DQN, PPO
    torch.set_num_threads(1)  # mạng nhỏ: 1 luồng nhanh hơn nhiều luồng tranh nhau (xem train_one trong train.py)
    return {"ppo": PPO, "dqn": DQN, "a2c": A2C}[name]


@dataclass
class TrainConfig:
    timesteps: int = 500_000
    n_envs: int = 4
    eval_every: int = 25_000
    val_days: int = 3                 # số ngày val mỗi institution dùng để chọn checkpoint
    calendar: bool = True
    horizon: int = 3                  # số bước dự báo đưa vào quan sát
    action: str = "delta"            # delta (thêm -2..+2) | margin (chọn hệ số an toàn), xem env/observation.py
    memory: bool = False              # thêm hành động trước vào quan sát (ObsConfig.memory)
    stabilize: str = ""               # lọc scale-in khi train và evaluate, ví dụ "o1" (ObsConfig.stabilize)
    weights: RewardWeights = field(default_factory=RewardWeights)
    v_max: float = 0.01               # ppo_lag: tỉ lệ vi phạm cho phép
    eta: float = 50.0                 # ppo_lag: tốc độ cập nhật beta
    quick: bool = False

    @classmethod
    def make(cls, quick: bool = False, **kw) -> TrainConfig:
        """quick: 20.000 bước, chấm val mỗi 5.000 bước trên 1 ngày mỗi institution (vài phút, chỉ để thử)."""
        base = cls(timesteps=20_000, eval_every=5_000, val_days=1, quick=True) if quick else cls()
        return replace(base, **{k: v for k, v in kw.items() if v is not None})

    def as_dict(self) -> dict:
        return asdict(self)
