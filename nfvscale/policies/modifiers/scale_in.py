"""Tùy chọn GIẢM DAO ĐỘNG (dùng được với mọi policy gốc, chỉ tác động khi policy gốc muốn BỚT instance):
  o1[H]    Cửa sổ ổn định nhìn về tương lai (phiên bản dự báo của stabilization window trong Kubernetes HPA):
           chỉ bớt xuống mức đủ cho tải dự báo lớn nhất của H bước tới (mặc định 6 = 1 giờ).
           Ví dụ đang 7, policy muốn 5, nhưng P90 trong 1 giờ tới cần 7: giữ 7.
  cd[K]    Cooldown: không bớt trong K bước sau một lần thêm (mặc định 2).
  db[n]    Vùng chết: chỉ bớt khi thừa ít nhất n instance (mặc định 2).
  sm[β]    Làm mượt scale-in (Kumar, Verma, Buyya 2026): mỗi bước chỉ bớt trần(β x phần thừa), β mặc định 0,6.
           Ví dụ đang 10, cần 5: bớt 3 (còn 7), bước sau bớt 2, ...
"""
from __future__ import annotations

import math

import numpy as np

from nfvscale.forecast import make_forecaster
from nfvscale.policies.base import Policy
from nfvscale.policies.forecast import ForecastPolicy
from nfvscale.sim import queueing as Q

H_LONG = 6


class ScaleInFilter:
    """Lọc lệnh scale-in bằng o1 / cd / db / sm (xem đầu file). Lệnh thêm instance giữ nguyên.
    Dùng cho Stabilized (bọc policy lúc evaluate) và cho ActionMap của môi trường RL (lúc train và evaluate)."""

    def __init__(self, mods: dict, forecaster=None, forecast_model: str = "tft_q"):
        self.o1 = int(mods["o1"] or H_LONG) if "o1" in mods else None
        self.cd = int(mods["cd"] or 2) if "cd" in mods else None
        self.db = int(mods["db"] or 2) if "db" in mods else None
        self.sm = (mods["sm"] or 0.6) if "sm" in mods else None
        self.f = forecaster
        if self.o1 and self.f is None:
            self.f = make_forecaster(forecast_model)
        self.path = None   # hàm (run, H) -> đường quantile; None thì dùng P90 của forecaster

    def reset(self, run):
        self.burst = run.intra.burst()
        self.last_out = -10**9

    def _long_need(self, run) -> int:
        if self.path is not None:
            x = self.path(run, self.o1)
        else:
            x = np.asarray(self.f.predict(run, self.o1)[1], dtype=float)
        p = run.scn.profile
        return int(Q.c_need(float(np.nanmax(x)) * self.burst, p.capacity, p.rho_sla))

    def apply(self, run, want: int) -> int:
        want, cur = int(want), int(run.sim.c_total)
        if want < cur:
            if self.o1:
                want = max(want, min(cur, self._long_need(run)))
            if self.cd is not None and run.t - self.last_out <= self.cd:
                want = cur
            if self.db is not None and cur - want < self.db:
                want = cur
            if self.sm is not None and want < cur:
                want = cur - math.ceil(self.sm * (cur - want))
        if want > cur:
            self.last_out = run.t
        return want


class Stabilized(Policy):
    """Bọc một policy bất kỳ, lọc lệnh scale-in bằng ScaleInFilter."""

    def __init__(self, inner: Policy, mods: dict, forecast_model: str = "tft_q"):
        self.inner = inner
        self.uses_forecast = isinstance(inner, ForecastPolicy)
        self.filter = ScaleInFilter(mods, inner.f if self.uses_forecast else None, forecast_model)
        if self.uses_forecast:   # o1 nhìn cùng quantile với policy gốc
            self.filter.path = inner.quantile_path

    def reset(self, run):
        self.inner.reset(run)
        self.filter.reset(run)
        if self.uses_forecast:
            self.filter.burst = self.inner.burst

    def act(self, run):
        return self.filter.apply(run, self.inner.act(run))
