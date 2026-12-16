"""Các tùy chọn gắn thêm vào một policy: tăng SARate (sarate.py) và giảm dao động (scale_in.py).

Cú pháp: <policy gốc>+<tùy chọn>+<tùy chọn>...   ví dụ  fcast:tft_q+aci+o1,  ppo:fcast:tft_q@margin+o1+sm
  aci[γ], b<q>, react[f]        tăng SARate, chỉ dùng với policy gốc fcast:<model>
  o1[H], cd[K], db[n], sm[β]    giảm dao động, dùng với mọi policy gốc
Ý nghĩa từng tùy chọn: xem đầu file sarate.py và scale_in.py.
"""
from __future__ import annotations

import re
from collections.abc import Callable

from nfvscale.policies.base import Policy
from nfvscale.policies.modifiers.sarate import TunedForecast
from nfvscale.policies.modifiers.scale_in import ScaleInFilter, Stabilized

SARATE_MODS = {"aci", "b", "react"}


def parse_mods(text: str) -> dict[str, float | None]:
    """'aci0.02+o1+b75' -> {'aci': 0.02, 'o1': None, 'b': 75.0}."""
    out: dict[str, float | None] = {}
    for tok in [t for t in text.split("+") if t]:
        m = re.fullmatch(r"(aci|react|o1|cd|db|sm|b)([0-9.]*)", tok)
        if not m:
            raise ValueError(f"Tùy chọn '{tok}' không hợp lệ. Có: aci[γ], b<q>, react[f], o1[H], cd[K], db[n], sm[β]")
        out[m.group(1)] = float(m.group(2)) if m.group(2) else None
    if "b" in out and out["b"] is None:
        raise ValueError("Tùy chọn b cần quantile, ví dụ b75")
    return out


def apply_modifiers(base_spec: str, mod_text: str, make_base: Callable[[str], Policy]) -> Policy:
    """Tạo policy base_spec có thêm các tùy chọn mod_text. make_base: hàm tạo policy gốc từ tên (make_policy)."""
    mods = parse_mods(mod_text)
    s_mods = {k: v for k, v in mods.items() if k in SARATE_MODS}
    o_mods = {k: v for k, v in mods.items() if k not in SARATE_MODS}
    if s_mods:
        name, _, arg = base_spec.partition(":")
        if name != "fcast":
            raise ValueError("aci, b<q>, react chỉ dùng với fcast:<model>")
        model, _, q = arg.partition(":")
        inner: Policy = TunedForecast(model, q or "p90", s_mods)
    else:
        inner = make_base(base_spec)
    return Stabilized(inner, o_mods) if o_mods else inner


__all__ = ["ScaleInFilter", "Stabilized", "TunedForecast", "apply_modifiers", "parse_mods"]
