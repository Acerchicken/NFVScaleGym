"""Bốn policy tham chiếu của bước 4 (mục 7 của kế hoạch)."""
from __future__ import annotations

import math

import numpy as np

from nfvscale.env.episode import EpisodeRun, lead_steps
from nfvscale.sim import queueing as Q


class Policy:
    name = "policy"

    def reset(self, run: EpisodeRun) -> None:
        """Gọi một lần đầu mỗi ngày."""

    def act(self, run: EpisodeRun) -> int:
        """Trả về tổng số instance muốn có ở bước run.t (simulator tự cắt về [c_min, c_max])."""
        raise NotImplementedError


class Static(Policy):
    """Luôn giữ c cần của mức tải P99 train set. Đắt nhất, gần như không vi phạm."""

    def act(self, run):
        return run.data.series.c_static


class Threshold(Policy):
    """Luật ngưỡng kiểu OSM/Tacker: utilization > hi hai bước liền thì +1; < lo hai bước liền thì -1;
    sau mỗi lần scale nghỉ 2 bước."""

    def __init__(self, hi: float = 0.8, lo: float = 0.4, cooldown: int = 2):
        self.hi, self.lo, self.cooldown = hi, lo, int(cooldown)

    def reset(self, run):
        self.high = self.low = self.rest = 0

    def act(self, run):
        c = run.sim.c_total
        if not run.results:
            return c
        rho = run.results[-1].rho
        self.high = self.high + 1 if rho > self.hi else 0
        self.low = self.low + 1 if rho < self.lo else 0
        if self.rest > 0:
            self.rest -= 1
            return c
        if self.high >= 2:
            self.high = self.low = 0
            self.rest = self.cooldown
            return c + 1
        if self.low >= 2:
            self.high = self.low = 0
            self.rest = self.cooldown
            return c - 1
        return c


class HPA(Policy):
    """Kubernetes Horizontal Pod Autoscaler (CT11): c_mới = trần(c x rho_hiện_tại / rho*).

    Giữ nguyên nếu rho / rho* trong khoảng 0,9-1,1 (dung sai 10 %). Chỉ giảm khi mọi khuyến nghị trong window ổn định
    (mặc định 5 phút, ít nhất 1 bước) đều thấp hơn, tức lấy khuyến nghị lớn nhất trong window.
    c là số instance đang phục vụ (pod sẵn sàng), rho đo trên các instance đó, như HPA thật.
    """

    def __init__(self, target: float = 0.6, tolerance: float = 0.1, window_s: float = 300.0):
        self.target, self.tol, self.window_s = target, tolerance, window_s

    def reset(self, run):
        self.recs: list[int] = []
        self.window = max(1, math.ceil(self.window_s / run.scn.step_s))

    def act(self, run):
        c_total = run.sim.c_total
        if not run.results:
            return c_total
        r = run.results[-1]
        ratio = r.rho / self.target if np.isfinite(r.rho) else 10.0
        c_now = max(1.0, r.c_eff)
        rec = c_total if abs(ratio - 1.0) <= self.tol else int(math.ceil(c_now * ratio - 1e-9))
        self.recs = (self.recs + [rec])[-self.window:]
        if rec >= c_total:
            return rec
        return min(c_total, max(self.recs))  # giảm từ từ: theo khuyến nghị lớn nhất trong window ổn định


class Oracle(Policy):
    """Biết trước tải thật (cả dao động từng phút) của các bước sắp tới. Đặt số instance đủ cho phút đỉnh,
    với utilization rho_SLA, trong khoảng từ bây giờ đến lúc instance mới kịp khởi động (p90). Trần có thể đạt."""

    def reset(self, run):
        p = run.scn.profile
        lam = run.data.window(0, run.data.steps + LOOK)
        G = np.vstack([run.G, np.repeat(run.G[-1:], LOOK, axis=0)])
        self.need = Q.c_need(lam * G.max(axis=1), p.capacity, p.rho_sla)
        self.lead = lead_steps(run.scn)

    def act(self, run):
        t = run.t
        return int(self.need[t:t + self.lead + 1].max())


LOOK = 12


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
        from nfvscale.forecast import make_forecaster
        self.model, self.q = model, quantile
        self.k = quantile_weight(quantile)
        self.f = make_forecaster(model)

    def reset(self, run):
        self.lead = lead_steps(run.scn)
        self.burst = burst_factor(run.intra)

    def act(self, run):
        p50, p90 = self.f.predict(run, self.lead + 1)
        p50 = np.asarray(p50, dtype=float)
        x = np.maximum(0.0, p50 + self.k * (np.asarray(p90, dtype=float) - p50))
        p = run.scn.profile
        return int(Q.c_need(np.nanmax(x) * self.burst, p.capacity, p.rho_sla))


def quantile_weight(q: str) -> float:
    """'p70' -> z_0,7 / z_0,9 = 0,409 (vị trí giữa P50 = 0 và P90 = 1). Nhận p50 đến p99."""
    from scipy.stats import norm
    try:
        level = int(q.lower().removeprefix("p"))
    except ValueError:
        level = -1
    if not (q.lower().startswith("p") and 50 <= level <= 99):
        raise ValueError(f"Quantile phải dạng p50..p99, ví dụ p90, không phải '{q}'")
    return float(norm.ppf(level / 100) / norm.ppf(0.9))


def burst_factor(intra) -> float:
    """Trung vị của (phút cao nhất / trung bình bước) trong kho dao động, có tính hệ số khuếch đại."""
    if not intra.enabled:
        return 1.0
    w = intra.windows
    if intra.amplify != 1.0:
        w = np.maximum(0.0, 1.0 + intra.amplify * (w - 1.0))
        w = w / w.mean(axis=1, keepdims=True)
    return float(np.median(w.max(axis=1)))
