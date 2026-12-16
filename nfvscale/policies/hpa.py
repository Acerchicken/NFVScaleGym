"""Policy hpa: Kubernetes Horizontal Pod Autoscaler."""
from __future__ import annotations

import math

import numpy as np

from nfvscale.policies.base import Policy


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
