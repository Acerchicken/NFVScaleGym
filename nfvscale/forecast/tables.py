"""Các thao tác trên bảng dữ liệu mà mọi forecaster dùng chung: trục thời gian, ma trận tải, bảng dự báo dài."""
from __future__ import annotations

import numpy as np
import pandas as pd

QUANTILE_COLS = ("p10", "p50", "p90")


def time_axis(df: pd.DataFrame) -> pd.DatetimeIndex:
    """Mọi mốc thời gian của bảng build_frame, theo thứ tự time_idx (0, 1, 2, ...)."""
    return pd.DatetimeIndex(df.drop_duplicates("time_idx").sort_values("time_idx")["t"])


def load_matrix(df: pd.DataFrame) -> tuple[list[str], np.ndarray]:
    """(mã các chuỗi, ma trận y dạng (chuỗi, thời gian)) từ bảng build_frame."""
    piv = df.pivot(index="series_id", columns="time_idx", values="y")
    return list(piv.index.astype(str)), piv.to_numpy(np.float64)


def long_table(series_ids, t, P: np.ndarray) -> pd.DataFrame:
    """Bảng dự báo dài: series_id, t (bước đầu tiên được dự báo), h (1..H, tức bước t + h - 1), p10, p50, p90.
    series_ids, t: một giá trị cho mỗi lần dự báo; P: mảng (số lần dự báo, H, 3)."""
    n, H, _ = P.shape
    return pd.DataFrame({
        "series_id": np.repeat(series_ids, H),
        "t": pd.to_datetime(np.repeat(t, H), utc=True),
        "h": np.tile(np.arange(1, H + 1), n),
        **{q: P[:, :, i].reshape(-1) for i, q in enumerate(QUANTILE_COLS)},
    })


def load_scale(series_id: pd.Series, scales: dict) -> np.ndarray:
    """Trung vị tải train của institution ở từng dòng (nhân vào y để ra tải thật)."""
    return series_id.map({s: v["load"] for s, v in scales.items() if not s.startswith("_")}).to_numpy(float)
