"""Các policy co giãn. Mỗi policy nhận EpisodeRun (đã chạy đến bước t) và trả về tổng số instance muốn có.

Tên dùng trong lệnh evaluate, có thể kèm tham số sau dấu hai chấm:
  static                 giữ cố định số instance cần ở P99 train set
  threshold[:hi,lo]      luật ngưỡng kiểu MANO, mặc định 0,8 và 0,4
  hpa[:rho*]             Kubernetes HPA (CT11), mặc định rho* = 0,6
  oracle                 biết trước tải thật của tương lai (trần có thể đạt)
  fcast:<model>[:pXX]    co giãn theo quantile XX của forecaster (mặc định p90), ví dụ fcast:tft_q,
                         fcast:tft_q:p50, fcast:season_week:p95
                         (cần chạy forecast-bench trước để có cache dự báo của tập đang đánh giá)
  ppo:base, ppo:fcast:tft_q, dqn, a2c, ppo_lag[:...][@tag]
                         policy RL đã train bằng lệnh train (xem nfvscale/rl/spec.py)
"""
from __future__ import annotations

from nfvscale.policies.baselines import HPA, ForecastPolicy, Oracle, Policy, Static, Threshold

REGISTRY = {"static": Static, "threshold": Threshold, "hpa": HPA, "oracle": Oracle}


def make_policy(spec: str) -> Policy:
    from nfvscale.rl.spec import is_rl
    if is_rl(spec):
        from nfvscale.rl.policy import RLPolicy
        return RLPolicy(spec)
    name, _, arg = spec.partition(":")
    if name == "fcast":
        model, _, q = arg.partition(":")
        if not model:
            raise ValueError("Cần tên model dự báo, ví dụ fcast:tft_q")
        pol = ForecastPolicy(model, q or "p90")
    elif name in REGISTRY:
        pol = REGISTRY[name](*([float(x) for x in arg.split(",") if x] if arg else []))
    else:
        raise KeyError(f"Không có policy '{name}'. Có: {', '.join(REGISTRY)}, fcast:<model>, "
                       f"ppo|ppo_lag|dqn|a2c[:base|:fcast:<model>][@tag]")
    pol.name = spec
    return pol


__all__ = ["make_policy", "REGISTRY", "Policy"]
