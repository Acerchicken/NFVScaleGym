"""Các chính sách co giãn. Mỗi chính sách nhận EpisodeRun (đã chạy đến bước t) và trả về tổng số instance muốn có.

Tên dùng trong lệnh evaluate, có thể kèm tham số sau dấu hai chấm:
  static                 giữ cố định số instance cần ở P99 tập train
  threshold[:hi,lo]      luật ngưỡng kiểu MANO, mặc định 0,8 và 0,4
  hpa[:rho*]             Kubernetes HPA (CT11), mặc định rho* = 0,6
  oracle                 biết trước tải thật của tương lai (trần có thể đạt)
  fcast:<mô hình>[:p50]  co giãn theo P90 (hoặc P50) của bộ dự báo, ví dụ fcast:tft_q, fcast:season_week
                         (cần chạy forecast-bench trước để có bộ đệm dự báo của tập đang đánh giá)
"""
from __future__ import annotations

from nfvscale.policies.baselines import HPA, ForecastPolicy, Oracle, Policy, Static, Threshold

REGISTRY = {"static": Static, "threshold": Threshold, "hpa": HPA, "oracle": Oracle}


def make_policy(spec: str) -> Policy:
    name, _, arg = spec.partition(":")
    if name == "fcast":
        model, _, q = arg.partition(":")
        if not model:
            raise ValueError("Cần tên mô hình dự báo, ví dụ fcast:tft_q")
        pol = ForecastPolicy(model, q or "p90")
        pol.name = spec
        return pol
    if name not in REGISTRY:
        raise KeyError(f"Không có chính sách '{name}'. Có: {', '.join(REGISTRY)}, fcast:<mô hình>")
    args = [float(x) for x in arg.split(",") if x] if arg else []
    pol = REGISTRY[name](*args)
    pol.name = spec
    return pol


__all__ = ["make_policy", "REGISTRY", "Policy"]
