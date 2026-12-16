"""Policy fcast:<model>[:pXX]: co giãn theo quantile của forecaster."""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

from nfvscale.forecast import make_forecaster
from nfvscale.policies.base import Policy
from nfvscale.scenario import lead_steps
from nfvscale.sim import queueing as Q


def level_weight(level: float) -> float:
    """z_level / z_0,9: vị trí của một quantile trên thang P50 = 0, P90 = 1. Ví dụ 0,7 -> 0,409; 0,95 -> 1,283."""
    return float(norm.ppf(level) / norm.ppf(0.9))


def parse_quantile(q: str) -> float:
    """'p70' -> 0,7. Nhận p50 đến p99."""
    try:
        level = int(q.lower().removeprefix("p"))
    except ValueError:
        level = -1
    if not (q.lower().startswith("p") and 50 <= level <= 99):
        raise ValueError(f"Quantile phải dạng p50..p99, ví dụ p90, không phải '{q}'")
    return level / 100


def quantile_weight(q: str) -> float:
    """'p70' -> z_0,7 / z_0,9 = 0,409 (vị trí giữa P50 = 0 và P90 = 1). Nhận p50 đến p99."""
    return level_weight(parse_quantile(q))


class ForecastPolicy(Policy):
    """Co giãn theo dự báo (fcast:<model>[:pXX]): đặt đủ instance cho tải dự báo lớn nhất trong khoảng
    từ bây giờ đến lúc instance mới kịp khởi động, nhân với hệ số đỉnh trong bước:
        c = trần( max(P90 của các bước t..t+lead) x b / (mu x rho_SLA) )
    b là trung vị của (phút cao nhất / trung bình bước) trong kho dao động AGG23, ví dụ 1,15: đỉnh từng phút
    thường cao hơn trung bình 10 phút khoảng 15 %. Giống oracle nhưng thay tải thật bằng dự báo, nên mọi khác biệt
    với oracle là do sai số dự báo.

    Quantile khác P50 và P90 (dùng cho TN4, ví dụ p70, p95) suy ra từ P50 và P90 của cache, coi sai số dự báo
    phân phối chuẩn: P_q = P50 + z_q / z_0,9 x (P90 - P50), z là quantile của phân phối chuẩn chuẩn tắc.
    Ví dụ P50 = 100, P90 = 130: P70 = 100 + 0,524 / 1,282 x 30 = 112; P95 = 100 + 1,645 / 1,282 x 30 = 138."""

    def __init__(self, model: str, quantile: str = "p90"):
        self.model, self.q = model, quantile
        self.k = quantile_weight(quantile)
        self.f = make_forecaster(model)

    def reset(self, run):
        self.lead = lead_steps(run.scn)
        self.burst = run.intra.burst()

    def weight(self, run) -> float:
        """Vị trí của quantile đang dùng trên thang P50 = 0, P90 = 1 (xem level_weight)."""
        return self.k

    def quantile_path(self, run, H: int) -> np.ndarray:
        """Tải dự báo ở quantile đang dùng cho H bước tới, bắt đầu từ bước run.t."""
        p50, p90 = self.f.predict(run, H)
        p50 = np.asarray(p50, dtype=float)
        return np.maximum(0.0, p50 + self.weight(run) * (np.asarray(p90, dtype=float) - p50))

    def instances_for(self, run, load: float) -> int:
        """Số instance đủ cho tải trung bình bước là load, đã tính đỉnh trong bước (burst) và rho_SLA."""
        p = run.scn.profile
        return int(Q.c_need(load * self.burst, p.capacity, p.rho_sla))

    def act(self, run):
        return self.instances_for(run, np.nanmax(self.quantile_path(run, self.lead + 1)))
