"""Bước 6: học tăng cường (RL) cho bài toán co giãn.

  spec.py         tên cấu hình RL (ppo:fcast:tft_q, dqn, ppo_lag, ...) và thư mục lưu model
  config.py       hyperparameter của từng thuật toán và TrainConfig
  validation.py   chấm điểm trên val để chọn checkpoint, kiểm tra hội tụ
  callbacks.py    callback lúc train: chấm val định kỳ, cập nhật Lagrange (PPO-Lagrangian)
  train.py        lệnh train: Stable-Baselines3, TensorBoard, tổng kết các seed
Policy dùng model đã train trong lệnh evaluate: nfvscale/policies/rl.py.
Cần cài: pip install -e ".[rl]"
"""
from nfvscale.rl.spec import ALGOS, RLSpec, is_rl

__all__ = ["ALGOS", "RLSpec", "is_rl"]
