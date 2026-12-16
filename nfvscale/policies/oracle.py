"""Policy oracle: biết trước tải thật, là cận trên để so sánh."""
from __future__ import annotations

import numpy as np

from nfvscale.policies.base import Policy
from nfvscale.scenario import lead_steps
from nfvscale.sim import queueing as Q

LOOK = 12   # số bước tương lai lấy thêm sau cuối ngày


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
