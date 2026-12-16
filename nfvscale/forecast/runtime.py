"""Forecaster lúc chạy: dùng trong môi trường Gym và policy fcast:<model>. Không tính dự báo mới mà đọc cache.

Giao diện chung: predict(run, H) trả về (P50, P90), mỗi cái là mảng H giá trị tải (cùng đơn vị với tải)
cho các bước run.t, run.t + 1, ..., run.t + H - 1.

  perfect     tải thật của tương lai (chỉ để thử, là "trần" của dự báo)
  yesterday   tải cùng giờ hôm qua, P90 = 1,2 x P50 (bộ thử nhanh của bước 4, không cần cache)
  naive, season_day, season_week, holt_winters, lstm_q, tft_q
              đọc cache dự báo do lệnh forecast-bench ghi ở results/forecast/<scenario>/<model>/pred_<tập>.parquet
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from nfvscale.forecast.registry import ALL_MODELS
from nfvscale.paths import results_root
from nfvscale.scenario import Scenario


def forecast_dir(scn: Scenario) -> Path:
    return results_root() / "forecast" / scn.name


def cache_path(scn: Scenario, model: str, split: str) -> Path:
    return forecast_dir(scn) / model / f"pred_{split}.parquet"


class Forecaster:
    name = "forecaster"

    def predict(self, run, H: int) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError


class PerfectForecast(Forecaster):
    """Tải thật của tương lai (dùng cho ppo:fcast:perfect và để thử). P50 = P90 = tải thật."""
    name = "perfect"

    def predict(self, run, H):
        x = run.data.window(run.t, run.t + H)
        return x, x


class SeasonalNaive(Forecaster):
    """Tải cùng giờ hôm qua. P90 = P50 x (1 + hệ số), hệ số mặc định 0,2."""
    name = "yesterday"

    def __init__(self, margin: float = 0.2):
        self.margin = margin

    def predict(self, run, H):
        day = run.data.steps
        x = run.data.window(run.t - day, run.t - day + H)
        return x, x * (1 + self.margin)


class CachedForecaster(Forecaster):
    """Đọc dự báo đã tính sẵn (forecast-bench) theo (institution, thời điểm). Nạp mọi tập có cache (train/val/test).
    Bước nào không có trong cache thì dùng tải cùng giờ hôm qua (và cảnh báo một lần)."""

    def __init__(self, model: str):
        self.name = model
        self._tab: dict[str, tuple[np.ndarray, np.ndarray]] | None = None
        self._scn = None
        self._fallback = SeasonalNaive()
        self.misses = 0

    def _load(self, scn):
        if self._tab is not None and self._scn == scn.name:
            return self._tab
        files = sorted((forecast_dir(scn) / self.name).glob("pred_*.parquet"))
        if not files:
            raise FileNotFoundError(
                f"Chưa có dự báo của '{self.name}' cho {scn.name}. Chạy trước: python -m nfvscale forecast-bench "
                f"--scenario {scn.name} --models {self.name} --split <train|val|test>")
        df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        df = df.drop_duplicates(["series_id", "t", "h"]).sort_values(["series_id", "t", "h"])
        H = int(df["h"].max())
        tab = {}
        for sid, g in df.groupby("series_id", sort=False):
            n = len(g) // H
            t = pd.DatetimeIndex(g["t"].to_numpy()[::H]).as_unit("ns").asi8
            P = g[["p50", "p90"]].to_numpy(np.float64).reshape(n, H, 2)
            tab[str(sid)] = (t, P)
        self._tab, self._scn = tab, scn.name
        return tab

    def predict(self, run, H):
        tab = self._load(run.scn)
        sid = run.data.series.series_id
        ts = (run.data.day + pd.Timedelta(seconds=int(run.t * run.scn.step_s))).as_unit("ns").value
        if sid in tab:
            t, P = tab[sid]
            i = int(np.searchsorted(t, ts))
            if i < len(t) and t[i] == ts:
                p = P[i, :H]
                if len(p) < H:  # cache có ít horizon hơn yêu cầu: lặp horizon cuối
                    p = np.vstack([p, np.repeat(p[-1:], H - len(p), axis=0)])
                return p[:, 0], p[:, 1]
        self.misses += 1
        if self.misses == 1:
            warnings.warn(f"Cache dự báo '{self.name}' thiếu {sid} lúc {pd.Timestamp(ts, tz='UTC')}: dùng tải hôm qua. "
                          f"Chạy forecast-bench cho tập này để có đủ dự báo.", stacklevel=2)
        return self._fallback.predict(run, H)


def make_forecaster(name: str | None) -> Forecaster | None:
    if not name or name == "none":
        return None
    table = {"perfect": PerfectForecast, "yesterday": SeasonalNaive}
    if name in table:
        return table[name]()
    if name in ALL_MODELS:
        return CachedForecaster(name)
    raise KeyError(f"Chưa có forecaster '{name}'. Có: {', '.join([*table, *ALL_MODELS])}")
