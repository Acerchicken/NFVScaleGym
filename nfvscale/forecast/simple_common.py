"""Phần chung của các forecaster đơn giản (naive, season_day, season_week, holt_winters): suy ra P10 và P90.

P10, P90 của các bộ này lấy từ sai số trên 4 tuần cuối train set: ví dụ nếu 90 % số lần tải thật nhỏ hơn
1,3 lần dự báo, thì P90 = 1,3 x dự báo (tính trên thang log để luôn dương).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from nfvscale.forecast.registry import WEEK, get_model
from nfvscale.forecast.tables import load_matrix, long_table, time_axis

QS = (0.1, 0.5, 0.9)


def point_forecast(name: str, Y: np.ndarray, H: int, params: dict | None = None) -> np.ndarray:
    """Dự báo điểm F[s, i, k] cho bước i + k, làm tại origin i (chỉ dùng dữ liệu tới bước i - 1). Y: (chuỗi, thời gian)."""
    entry = get_model(name)
    return entry.load().point(Y, H, **entry.params, **(params or {}))


def predict_simple(name: str, df: pd.DataFrame, origins: pd.DatetimeIndex | None, H: int,
                   train_end: pd.Timestamp) -> pd.DataFrame:
    """Dự báo cho mọi chuỗi trong df tại các origin thời gian (None = mọi bước). Trả về bảng dài
    series_id, t (bước đầu tiên được dự báo), h (1..H), p10, p50, p90 (thang y)."""
    ids, Y = load_matrix(df)
    times = time_axis(df)
    tr_end = int(np.searchsorted(times, train_end))
    fit = getattr(get_model(name).load(), "fit", None)
    F = point_forecast(name, Y, H, fit(Y, tr_end) if fit else None)
    # hiệu chỉnh quantile trên 4 tuần cuối train set, theo từng chuỗi và từng horizon h
    idx = np.arange(max(WEEK + H, tr_end - 4 * WEEK), tr_end - H)
    Qs = np.zeros((len(ids), H, 3))
    for k in range(H):
        err = np.log1p(np.maximum(Y[:, idx + k], 0)) - np.log1p(np.maximum(F[:, idx, k], 0))
        Qs[:, k, :] = np.nanquantile(err, QS, axis=1).T
    sel = np.arange(len(times)) if origins is None else np.searchsorted(times, origins)
    sel = sel[(sel >= 0) & (sel < len(times))]
    S, n = len(ids), len(sel)
    base = np.log1p(np.maximum(F[:, sel, :], 0))                   # (S, n, H), float32
    p10, p90 = np.expm1(base + Qs[:, None, :, 0]), np.expm1(base + Qs[:, None, :, 2])
    P = np.stack([p10, np.expm1(base), p90], axis=-1)              # P50 là chính dự báo điểm
    return long_table(np.repeat(ids, n), np.tile(times[sel].values, S), P.reshape(S * n, H, 3))
