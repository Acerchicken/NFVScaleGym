"""Bốc thời gian khởi động cho instance mới (CT7)."""
from __future__ import annotations

import numpy as np

from nfvscale.profiles import StartupSpec


class StartupSampler:
    """d = median x exp(sigma x z), z chuẩn tắc. Ví dụ trung vị 30 s, sigma 0,54: z = 1,28 cho d = 60 s (p90).

    scale nhân thêm vào mọi lần bốc (dùng khi quét độ nhạy hoặc làm nhiễu tham số lúc train).
    """

    def __init__(self, spec: StartupSpec, rng: np.random.Generator, scale: float = 1.0):
        self.spec, self.rng, self.scale = spec, rng, scale

    def sample(self, n: int) -> np.ndarray:
        med = self.spec.median_s * self.scale
        if n <= 0:
            return np.zeros(0)
        if self.spec.sigma == 0 or med == 0:
            return np.full(n, med, dtype=float)
        return med * np.exp(self.spec.sigma * self.rng.standard_normal(n))
