"""Policy threshold: luật ngưỡng theo utilization."""
from __future__ import annotations

from nfvscale.policies.base import Policy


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
