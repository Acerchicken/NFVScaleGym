"""Công thức trạng thái ổn định của một bước (CT2-CT6).

Mỗi instance là một hàng đợi M/M/1 riêng: bộ cân bằng tải băm theo luồng nên chia tải đều cho các instance.
  lam  tải đến (gói/giây hoặc phiên), mu  năng lực một instance, c  số instance đang phục vụ.
Mọi hàm nhận số thực hoặc mảng numpy.
"""
from __future__ import annotations

import numpy as np

from nfvscale.profiles import LN20


def c_need(lam, mu: float, rho_max: float):
    """CT2: số instance cần = trần(lam / (mu * rho_max)). Ví dụ 90.000 / (13.000 x 0,8) = 8,65 -> 9."""
    return np.ceil(np.asarray(lam, dtype=float) / (mu * rho_max) - 1e-9).astype(int)


def utilization(lam, c, mu: float):
    """CT3: utilization rho = lam / (c * mu). c = 0 mà có tải thì coi là vô cùng bận."""
    lam, c = np.asarray(lam, dtype=float), np.asarray(c, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = np.where(c > 0, lam / (c * mu), np.where(lam > 0, np.inf, 0.0))
    return rho


def mean_sojourn_s(lam, c, mu: float):
    """CT4: trễ trung bình W = 1 / (mu - lam/c) giây; vô cùng nếu instance quá tải (rho >= 1)."""
    rho = utilization(lam, c, mu)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(rho < 1, 1.0 / (mu * (1 - rho)), np.inf)


def p95_s(lam, c, mu: float):
    """CT4: p95 = ln(20) x W. Ví dụ 9 instance, 90.000 pps, mu 13.000: W = 1/3.000 s, p95 = 1,0 ms."""
    return LN20 * mean_sojourn_s(lam, c, mu)


def rho_sla(mu: float, d_ms: float, base_ms: float = 0.0) -> float:
    """CT5: rho_SLA = 1 - ln(20) / (mu * (D - trễ cơ bản)). Ví dụ mu 13.000, D 1,5 ms: 0,846."""
    budget = (d_ms - base_ms) / 1000.0
    return max(0.0, 1.0 - LN20 / (mu * budget)) if budget > 0 else 0.0


def drop_fraction(lam, c_ready, mu: float):
    """CT6: tỉ lệ bị bỏ = max(0, lam - c * mu) / lam. Ví dụ 90.000 pps, 6 instance: 12.000/90.000 = 13,3 %."""
    lam, cap = np.asarray(lam, dtype=float), np.asarray(c_ready, dtype=float) * mu
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(lam > 0, np.maximum(0.0, lam - cap) / lam, 0.0)
