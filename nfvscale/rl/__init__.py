"""Bước 6: học tăng cường (RL) cho bài toán co giãn.

  spec.py     tên cấu hình RL (ppo:fcast:tft_q, dqn, ppo_lag, ...) và thư mục lưu model
  train.py    lệnh train: Stable-Baselines3, chọn checkpoint theo val, TensorBoard, PPO-Lagrangian
Policy dùng model đã train trong lệnh evaluate: nfvscale/policies/rl.py.
Cần cài: pip install -e ".[rl]"
"""
from nfvscale.rl.spec import ALGOS, RLSpec, is_rl

__all__ = ["ALGOS", "RLSpec", "is_rl"]
