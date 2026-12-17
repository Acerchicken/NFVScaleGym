"""Forecaster gọi TFT (hoặc LSTM) tính trực tiếp ở từng bước, dùng cho demo.

Khác CachedForecaster: đầu vào là tải đã xảy ra trong phiên demo, gồm cả phần người xem bơm thêm. Không bơm thêm thì
kết quả trùng với cache của forecast-bench.
"""
from __future__ import annotations

import numpy as np

from nfvscale.forecast.features import build_frame
from nfvscale.forecast.neural_common import ENC, LY_MAX, load_model, time_index
from nfvscale.forecast.registry import get_model
from nfvscale.forecast.runtime import Forecaster
from nfvscale.scenario import Scenario


class LiveForecaster(Forecaster):
    def __init__(self, scn: Scenario, model: str, series_id: str, loaded: tuple | None = None):
        """loaded: kết quả load_model đã có, để đổi institution mà không phải nạp lại model."""
        self.name, self.sid = model, series_id
        self.net, self.params, scales, info = loaded or load_model(scn, model)
        self.forward = get_model(model).load().forward_quantiles
        self.H = int(info["H"])
        self.frame, scales = build_frame(scn, [series_id], scales)
        self.scale = scales[series_id]["load"]
        self.reset({})

    def reset(self, multipliers: dict[int, float], keep_cache: bool = False) -> None:
        """multipliers: {bước trong ngày: hệ số tải đã áp dụng}. Phiên demo ghi thêm vào đây sau
        mỗi bước. keep_cache: giữ các dự báo đã tính, chỉ đúng khi sắp chạy lại với cùng tải."""
        self.multipliers = multipliers
        if not keep_cache:
            self._cache: dict[int, np.ndarray] = {}   # {bước: dự báo}

    def quantiles(self, run) -> np.ndarray:
        """Mảng (H, 3): P10, P50, P90 của các bước run.t, run.t + 1, ... theo đơn vị tải."""
        if run.t not in self._cache:
            self._cache[run.t] = self._infer(run)
        return self._cache[run.t]

    def predict(self, run, H):
        p = self.quantiles(run)[:H]
        if len(p) < H:   # giống CachedForecaster: hỏi xa hơn thì lặp horizon cuối
            p = np.vstack([p, np.repeat(p[-1:], H - len(p), axis=0)])
        return p[:, 1], p[:, 2]

    def _infer(self, run) -> np.ndarray:
        import torch
        from pytorch_forecasting import TimeSeriesDataSet
        day0 = time_index(self.frame, run.data.day)
        now = day0 + run.t
        idx = self.frame["time_idx"]
        w = self.frame[(idx >= now - ENC) & (idx < now + self.H)].copy()
        step = w["time_idx"].to_numpy() - day0
        m = np.array([self.multipliers.get(int(s), 1.0) for s in step])
        load = w["load"].to_numpy(float) * m
        flows = np.expm1(w["flows"].to_numpy(float)) * m   # coi số flow tăng cùng tỉ lệ với tải
        future = w["time_idx"].to_numpy() >= now
        load[future] = flows[future] = 0.0                 # chắc chắn model không nhìn thấy tương lai
        w["load"], w["y"] = load.astype("float32"), (load / self.scale).astype("float32")
        w["ly"], w["flows"] = np.log1p(load / self.scale).astype("float32"), np.log1p(flows).astype("float32")
        ds = TimeSeriesDataSet.from_parameters(self.params, w, predict=False, stop_randomization=True)
        x, _ = next(iter(ds.to_dataloader(train=False, batch_size=1, num_workers=0)))
        with torch.no_grad():
            out = torch.expm1(self.forward(self.net, x).clamp(max=LY_MAX))
        return out[0].numpy().astype(float) * self.scale
