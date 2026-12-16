"""holt_winters: làm trơn hàm mũ có mùa vụ theo ngày (Holt-Winters cộng tính, bỏ thành phần xu hướng).

  mức   l = a x (y - mùa cũ) + (1 - a) x l
  mùa   s = c x (y - l) + (1 - c) x mùa cũ
  dự báo = l + mùa của giờ đó
a, c chọn trên train set bằng cách thử vài giá trị (hàm fit).
"""
from __future__ import annotations

import numpy as np

from nfvscale.forecast.registry import DAY


def point(Y: np.ndarray, H: int, alpha: float = 0.3, gamma: float = 0.1, m: int = DAY) -> np.ndarray:
    S, T = Y.shape
    F = np.full((S, T, H), np.nan, dtype=np.float32)
    level = Y[:, :m].mean(axis=1)
    season = Y[:, :m] - level[:, None]
    for t in range(m, T):
        for k in range(H):
            F[:, t, k] = level + season[:, (t + k) % m]
        y = Y[:, t]
        ph = t % m
        new_level = alpha * (y - season[:, ph]) + (1 - alpha) * level
        season[:, ph] = gamma * (y - new_level) + (1 - gamma) * season[:, ph]
        level = new_level
    return F


def fit(Y: np.ndarray, train_end: int) -> dict:
    best, arg = np.inf, {}
    sub = Y[: min(len(Y), 20), :train_end]
    for a in (0.1, 0.3, 0.6):
        for c in (0.05, 0.2):
            F = point(sub, 1, a, c)
            err = np.nanmean(np.abs(F[:, DAY * 7:, 0] - sub[:, DAY * 7:]))
            if err < best:
                best, arg = err, {"alpha": a, "gamma": c}
    return arg
