"""Mô phỏng từng gói tin cho MỘT instance, dùng để kiểm chứng công thức CT4 (lệnh check-sim).

Gói đến ngẫu nhiên (Poisson) với tốc độ không đổi trong từng đoạn (mỗi đoạn = 1 phút), xếp hàng và được xử lý
lần lượt. Thời gian xử lý mỗi gói ngẫu nhiên theo phân phối mũ (giống giả định M/M/1 của công thức), hoặc cố định
(M/D/1, gần với firewall thật hơn: gói nào cũng tốn chừng ấy CPU).

Thời gian chờ tính bằng công thức Lindley:  W_n = max(0, W_(n-1) + S_(n-1) - A_n)
  W_n  thời gian gói n phải chờ trong hàng đợi
  S_n  thời gian xử lý gói n
  A_n  khoảng cách giữa lúc gói n-1 và gói n đến
Viết lại không cần vòng lặp: X_n = tổng (S_(i-1) - A_i) với i = 1..n, rồi W_n = X_n - min(0, X_1, ..., X_n).
Trễ của gói = W_n + S_n.
"""
from __future__ import annotations

import numpy as np


def arrivals(rates: np.ndarray, seg_s: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Thời điểm đến (giây) và số thứ tự đoạn của từng gói. rates: gói/giây của mỗi đoạn."""
    rates = np.asarray(rates, dtype=float)
    n = rng.poisson(np.maximum(rates, 0) * seg_s)
    seg = np.repeat(np.arange(len(rates)), n)
    t = seg * seg_s + rng.uniform(0.0, seg_s, n.sum())
    order = np.argsort(t, kind="stable")
    return t[order], seg[order]


def sojourn_times(t: np.ndarray, mu: float, rng: np.random.Generator, service: str = "exp") -> np.ndarray:
    """Trễ (chờ + xử lý, giây) của từng gói đến lúc t, một hàng đợi FIFO năng lực mu gói/giây."""
    n = len(t)
    if n == 0:
        return np.zeros(0)
    s = rng.exponential(1.0 / mu, n) if service == "exp" else np.full(n, 1.0 / mu)
    x = np.concatenate([[0.0], np.cumsum(s[:-1] - np.diff(t))])
    w = x - np.minimum.accumulate(x)  # x[0] = 0 nên min luôn tính cả 0
    return w + s


def p95_by_segment(rates: np.ndarray, seg_s: float, mu: float, rng: np.random.Generator,
                   service: str = "exp") -> tuple[np.ndarray, np.ndarray]:
    """p95 trễ (giây) và số gói của từng đoạn."""
    t, seg = arrivals(rates, seg_s, rng)
    d = sojourn_times(t, mu, rng, service)
    out = np.full(len(rates), np.nan)
    cnt = np.bincount(seg, minlength=len(rates))
    for k in range(len(rates)):
        if cnt[k] >= 100:
            out[k] = np.percentile(d[seg == k], 95)
    return out, cnt
