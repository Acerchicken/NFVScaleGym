"""Các forecaster đơn giản, làm mốc so sánh cho TFT và LSTM.

  naive         tải bước kế tiếp = tải bước vừa rồi
  season_day    tải = tải cùng giờ hôm qua (lùi 144 bước)
  season_week   tải = tải cùng giờ tuần trước (lùi 1.008 bước)
  holt_winters  làm trơn hàm mũ có mùa vụ theo ngày (Holt-Winters cộng tính, bỏ thành phần xu hướng):
                  mức   l = a x (y - mùa cũ) + (1 - a) x l
                  mùa   s = c x (y - l) + (1 - c) x mùa cũ
                  dự báo = l + mùa của giờ đó
                a, c chọn trên train set bằng cách thử vài giá trị.
P10, P90 của các bộ này lấy từ sai số trên 4 tuần cuối train set: ví dụ nếu 90 % số lần tải thật nhỏ hơn
1,3 lần dự báo, thì P90 = 1,3 x dự báo (tính trên thang log để luôn dương).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DAY, WEEK = 144, 1008
QS = (0.1, 0.5, 0.9)
SIMPLE = ("naive", "season_day", "season_week", "holt_winters")


def _point(name: str, Y: np.ndarray, H: int, params: dict | None = None) -> np.ndarray:
    """Dự báo điểm F[s, i, k] cho bước i + k, làm tại origin i (chỉ dùng dữ liệu tới bước i - 1). Y: (chuỗi, thời gian)."""
    S, T = Y.shape
    F = np.full((S, T, H), np.nan, dtype=np.float32)
    for k in range(H):
        if name == "naive":
            F[:, 1:, k] = Y[:, :-1]
        elif name in ("season_day", "season_week"):
            lag = DAY if name == "season_day" else WEEK
            # bước i + k lùi đúng một chu kỳ; nếu bước đó còn ở tương lai so với origin thì lùi thêm chu kỳ
            back = lag * int(np.ceil((k + 1) / lag)) - k
            F[:, back:, k] = Y[:, :T - back]
    if name == "holt_winters":
        F = _holt_winters(Y, H, **(params or {}))
    return F


def _holt_winters(Y: np.ndarray, H: int, alpha: float = 0.3, gamma: float = 0.1, m: int = DAY) -> np.ndarray:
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


def fit_holt_winters(Y: np.ndarray, train_end: int) -> dict:
    best, arg = np.inf, {}
    sub = Y[: min(len(Y), 20), :train_end]
    for a in (0.1, 0.3, 0.6):
        for c in (0.05, 0.2):
            F = _holt_winters(sub, 1, a, c)
            err = np.nanmean(np.abs(F[:, DAY * 7:, 0] - sub[:, DAY * 7:]))
            if err < best:
                best, arg = err, {"alpha": a, "gamma": c}
    return arg


def predict_simple(name: str, df: pd.DataFrame, origins: pd.DatetimeIndex | None, H: int,
                   train_end: pd.Timestamp) -> pd.DataFrame:
    """Dự báo cho mọi chuỗi trong df tại các origin thời gian (None = mọi bước). Trả về bảng dài
    series_id, t (bước đầu tiên được dự báo), h (1..H), p10, p50, p90 (thang y)."""
    piv = df.pivot(index="series_id", columns="time_idx", values="y")
    ids = list(piv.index.astype(str))
    Y = piv.to_numpy(np.float64)
    times = pd.DatetimeIndex(df.drop_duplicates("time_idx").sort_values("time_idx")["t"])
    tr_end = int(np.searchsorted(times, train_end))
    params = fit_holt_winters(Y, tr_end) if name == "holt_winters" else None
    F = _point(name, Y, H, params)
    # hiệu chỉnh quantile trên 4 tuần cuối train set, theo từng chuỗi và từng horizon h
    cal = slice(max(WEEK + H, tr_end - 4 * WEEK), tr_end - H)
    Qs = np.zeros((len(ids), H, 3))
    for k in range(H):
        idx = np.arange(cal.start, cal.stop)
        err = np.log1p(np.maximum(Y[:, idx + k], 0)) - np.log1p(np.maximum(F[:, idx, k], 0))
        Qs[:, k, :] = np.nanquantile(err, QS, axis=1).T
    sel = np.arange(len(times)) if origins is None else np.searchsorted(times, origins)
    sel = sel[(sel >= 0) & (sel < len(times))]
    rows = []
    base = np.log1p(np.maximum(F[:, sel, :], 0))  # (S, n, H)
    for qi, q in enumerate(("p10", "p50", "p90")):
        v = np.expm1(base + (Qs[:, None, :, qi] if q != "p50" else 0.0))
        rows.append(v)
    S, n = len(ids), len(sel)
    out = pd.DataFrame({
        "series_id": np.repeat(ids, n * H),
        "t": np.tile(np.repeat(times[sel].values, H), S),
        "h": np.tile(np.arange(1, H + 1), S * n),
        "p10": rows[0].reshape(-1), "p50": rows[1].reshape(-1), "p90": rows[2].reshape(-1),
    })
    out["t"] = pd.to_datetime(out["t"], utc=True)
    return out
