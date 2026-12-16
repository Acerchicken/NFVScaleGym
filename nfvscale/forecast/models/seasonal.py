"""season_day: tải = tải cùng giờ hôm qua (lùi 144 bước); season_week: cùng giờ tuần trước (lùi 1.008 bước)."""
from __future__ import annotations

import numpy as np


def point(Y: np.ndarray, H: int, lag: int) -> np.ndarray:
    S, T = Y.shape
    F = np.full((S, T, H), np.nan, dtype=np.float32)
    for k in range(H):
        # bước i + k lùi đúng một chu kỳ; nếu bước đó còn ở tương lai so với origin thì lùi thêm chu kỳ
        back = lag * int(np.ceil((k + 1) / lag)) - k
        F[:, back:, k] = Y[:, :T - back]
    return F
