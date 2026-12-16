"""Dao động bên trong một bước (CT8).

Dữ liệu 10 phút chỉ cho tải trung bình. Để biết trong 10 phút đó tải lên xuống thế nào, ta bốc một khung
10 phút liên tục từ CESNET-AGG23 (1 phút một điểm), chia cho trung bình của khung để được 10 hệ số g_k có
trung bình bằng 1, rồi nhân với tải trung bình của bước: lam_k = lam_tb x g_k.
Ví dụ khung 95, 100, 98, 110, 120, 105, 97, 92, 90, 93 (trung bình 100) cho g = 0,95; 1,00; ...; 0,93.
amplify phóng đại dao động: g' = 1 + amplify x (g - 1). amplify 2 biến 1,20 thành 1,40 và 0,90 thành 0,80.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


class IntraStep:
    def __init__(self, windows: np.ndarray | None, k: int, amplify: float = 1.0, source: str = ""):
        self.k, self.amplify, self.source = int(k), float(amplify), source
        self.windows = None if windows is None or len(windows) == 0 else np.asarray(windows, dtype=float)

    @property
    def enabled(self) -> bool:
        return self.windows is not None and self.k > 1

    def burst(self, q: float | None = None) -> float:
        """Hệ số đỉnh trong bước: trung vị của (phút cao nhất / trung bình bước) trong kho, có tính amplify; q khác None
        thì lấy quantile q % thay cho trung vị. Ví dụ 1,15: phút cao nhất thường cao hơn trung bình 10 phút khoảng
        15 %. Không có dao động thì 1."""
        if not self.enabled:
            return 1.0
        if q is not None:
            return float(np.quantile(self._peaks(), q / 100.0))
        if not hasattr(self, "_burst"):
            self._burst = float(np.median(self._peaks()))
        return self._burst

    def _peaks(self) -> np.ndarray:
        """Phút cao nhất / trung bình bước của từng khung trong kho, sau khi phóng đại."""
        w = self.windows
        if self.amplify != 1.0:
            w = np.maximum(0.0, 1.0 + self.amplify * (w - 1.0))
            w = w / w.mean(axis=1, keepdims=True)
        return w.max(axis=1)

    @classmethod
    def flat(cls, k: int) -> "IntraStep":
        """Không dao động: g_k = 1 cho mọi phút."""
        return cls(None, k, source="không có (g = 1)")

    @classmethod
    def from_frame(cls, df: pd.DataFrame, step_s: int, sub_s: int = 60, amplify: float = 1.0,
                   source: str = "") -> "IntraStep":
        """df có cột t, load ở độ phân giải sub_s giây. Chỉ giữ khung đủ điểm, không thiếu, trung bình dương."""
        k = int(step_s // sub_s)
        if k <= 1:
            return cls(None, k, source="bước bằng độ phân giải dữ liệu, không cần")
        s = df[["t", "load"]].dropna()
        t = pd.to_datetime(s["t"], utc=True)
        start = t.dt.floor(f"{step_s}s")
        pos = ((t - start).dt.total_seconds() // sub_s).astype(int)
        mat = (pd.DataFrame({"w": start.dt.tz_convert(None).to_numpy(), "p": pos.to_numpy(), "v": s["load"].to_numpy(float)})
               .pivot_table(index="w", columns="p", values="v", aggfunc="mean"))
        mat = mat.reindex(columns=range(k)).dropna()
        x = mat.to_numpy(float)
        x = x[(x >= 0).all(axis=1) & (x.mean(axis=1) > 0)]
        return cls(x / x.mean(axis=1, keepdims=True), k, amplify, source)

    @classmethod
    def from_dataset(cls, dataset: str, step_s: int, amplify: float = 1.0) -> "IntraStep":
        """Đọc bảng chuẩn (thường là cesnet_agg23). Chưa prepare thì cảnh báo và trả về g = 1."""
        from nfvscale.data import load_processed
        try:
            df, meta = load_processed(dataset, columns=["t", "load"])
        except FileNotFoundError:
            warnings.warn(f"Chưa có bảng chuẩn {dataset}: bỏ intra-step fluctuation (g = 1). "
                          f"Chạy: python -m nfvscale prepare {dataset}", stacklevel=2)
            return cls.flat(int(step_s // 60))
        return cls.from_frame(df, step_s, int(meta.get("step_s", 60)), amplify, source=dataset)

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        if not self.enabled:
            return np.ones(max(self.k, 1))
        g = self.windows[rng.integers(len(self.windows))]
        if self.amplify != 1.0:
            g = np.maximum(0.0, 1.0 + self.amplify * (g - 1.0))
            g = g / g.mean()
        return g
