"""naive: tải bước kế tiếp = tải bước vừa rồi."""
from __future__ import annotations

import numpy as np


def point(Y: np.ndarray, H: int) -> np.ndarray:
    S, T = Y.shape
    F = np.full((S, T, H), np.nan, dtype=np.float32)
    for k in range(H):
        F[:, 1:, k] = Y[:, :-1]
    return F
