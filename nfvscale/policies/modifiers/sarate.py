"""Tùy chọn TĂNG SARATE (chỉ dùng với policy gốc fcast:<model>):
  aci[γ]   S1. Hiệu chỉnh mức quantile online theo Adaptive Conformal Inference (Gibbs & Candès, NeurIPS 2021):
           sau mỗi bước, α ← α + γ (α* − err), err = 1 nếu tải thật vượt mức dự báo đã dùng, α* = 1 − mức gốc
           (0,1 với p90). Mức dùng để scale là 1 − α, giữ riêng cho từng institution. γ mặc định 0,01.
           Ví dụ γ = 0,01: một bước bị vượt đẩy α từ 0,100 xuống 0,091 (mức 90,9 %); một bước không vượt
           nâng α lên 0,001. Về lâu dài tỉ lệ vượt tiến về đúng α*.
  b<q>     S3. Hệ số đỉnh trong bước lấy quantile q % của (phút cao nhất / trung bình bước) thay cho trung vị.
           Ví dụ b75, b90.
  react[f] S4. Fallback phản ứng: nếu tải thật của bước vừa rồi vượt mức dự báo đã dùng cho bước đó (dự báo hụt)
           thì tải tham chiếu bước này lấy ít nhất f x tải vừa đo. f mặc định 1,1.
"""
from __future__ import annotations

import numpy as np

from nfvscale.policies.forecast import ForecastPolicy, level_weight, parse_quantile


class TunedForecast(ForecastPolicy):
    """fcast:<model>[:pXX] cộng các tùy chọn S1 (aci), S3 (b<q>), S4 (react)."""

    def __init__(self, model: str, quantile: str, mods: dict):
        super().__init__(model, quantile)
        self.base_level = parse_quantile(quantile)
        self.gamma = (mods["aci"] or 0.01) if "aci" in mods else None
        self.bq = mods.get("b")
        self.react = (mods["react"] or 1.1) if "react" in mods else None
        self._alpha: dict[str, float] = {}
        self._seed = None

    def reset(self, run):
        super().reset(run)
        self.burst = run.intra.burst(self.bq)
        if run.seed != self._seed:  # mỗi seed bắt đầu lại từ mức gốc
            self._alpha, self._seed = {}, run.seed
        self._prev_x = None

    def level(self, run) -> float:
        if self.gamma is None:
            return self.base_level
        return 1.0 - self._alpha.get(run.data.series.series_id, 1.0 - self.base_level)

    def _observe_last(self, run) -> float | None:
        """Cập nhật α theo bước vừa chạy; trả về tải thật của bước đó."""
        if run.t == 0 or self._prev_x is None:
            return None
        lam = float(run.data.window(run.t - 1, run.t)[0])
        if self.gamma is not None and np.isfinite(lam):
            sid = run.data.series.series_id
            a_star = 1.0 - self.base_level
            a = self._alpha.get(sid, a_star)
            err = 1.0 if lam > self._prev_x else 0.0
            self._alpha[sid] = float(np.clip(a + self.gamma * (a_star - err), 0.005, 0.5))
        return lam

    def weight(self, run) -> float:
        return self.k if self.gamma is None else level_weight(self.level(run))

    def act(self, run):
        lam_prev = self._observe_last(run)
        missed = lam_prev is not None and self._prev_x is not None and lam_prev > self._prev_x
        x = self.quantile_path(run, self.lead + 1)
        self._prev_x = float(x[0])
        load = float(np.nanmax(x))
        if self.react is not None and missed:
            load = max(load, self.react * lam_prev)
        return self.instances_for(run, load)
