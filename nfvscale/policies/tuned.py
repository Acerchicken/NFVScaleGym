"""Giải pháp tăng SARate và giảm dao động (giai đoạn B và C của kế hoạch cải thiện bước 2).

Cú pháp: <policy gốc>+<tùy chọn>+<tùy chọn>...   ví dụ  fcast:tft_q+aci+o1,  ppo:fcast:tft_q@margin+o1+sm

Tùy chọn TĂNG SARATE (chỉ dùng với policy gốc fcast:<model>):
  aci[γ]   S1. Hiệu chỉnh mức quantile online theo Adaptive Conformal Inference (Gibbs & Candès, NeurIPS 2021):
           sau mỗi bước, α ← α + γ (α* − err), err = 1 nếu tải thật vượt mức dự báo đã dùng, α* = 1 − mức gốc
           (0,1 với p90). Mức dùng để scale là 1 − α, giữ riêng cho từng institution. γ mặc định 0,01.
           Ví dụ γ = 0,01: một bước bị vượt đẩy α từ 0,100 xuống 0,091 (mức 90,9 %); một bước không vượt
           nâng α lên 0,001. Về lâu dài tỉ lệ vượt tiến về đúng α*.
  b<q>     S3. Hệ số đỉnh trong bước lấy quantile q % của (phút cao nhất / trung bình bước) thay cho trung vị.
           Ví dụ b75, b90.
  react[f] S4. Fallback phản ứng: nếu tải thật của bước vừa rồi vượt mức dự báo đã dùng cho bước đó (dự báo hụt)
           thì tải tham chiếu bước này lấy ít nhất f x tải vừa đo. f mặc định 1,1.

Tùy chọn GIẢM DAO ĐỘNG (dùng được với mọi policy gốc, chỉ tác động khi policy gốc muốn BỚT instance):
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
import re

import numpy as np

from nfvscale.env.episode import lead_steps
from nfvscale.policies.baselines import ForecastPolicy, Policy
from nfvscale.sim import queueing as Q

H_LONG = 6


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


def burst_at(intra, q: float | None) -> float:
    """Hệ số đỉnh: trung vị (như cũ) hoặc quantile q % của (phút cao nhất / trung bình bước)."""
    if q is None or not intra.enabled:
        return intra.burst()
    w = intra.windows
    if intra.amplify != 1.0:
        w = np.maximum(0.0, 1.0 + intra.amplify * (w - 1.0))
        w = w / w.mean(axis=1, keepdims=True)
    return float(np.quantile(w.max(axis=1), q / 100.0))


def z_ratio(level: float) -> float:
    from scipy.stats import norm
    return float(norm.ppf(level) / norm.ppf(0.9))


class TunedForecast(ForecastPolicy):
    """fcast:<model>[:pXX] cộng các tùy chọn S1 (aci), S3 (b<q>), S4 (react)."""

    def __init__(self, model: str, quantile: str, mods: dict):
        super().__init__(model, quantile)
        self.base_level = float(quantile.lower().removeprefix("p")) / 100.0
        self.gamma = (mods["aci"] or 0.01) if "aci" in mods else None
        self.bq = mods.get("b")
        self.react = (mods["react"] or 1.1) if "react" in mods else None
        self._alpha: dict[str, float] = {}
        self._seed = None

    def reset(self, run):
        self.lead = lead_steps(run.scn)
        self.burst = burst_at(run.intra, self.bq)
        if run.seed != self._seed:  # mỗi seed bắt đầu lại từ mức gốc
            self._alpha, self._seed = {}, run.seed
        self._prev_x = None

    def level(self, run) -> float:
        if self.gamma is None:
            return self.base_level
        return 1.0 - self._alpha.get(run.data.series.series_id, 1.0 - self.base_level)

    def _observe_last(self, run) -> float | None:
        """Cập nhật α theo bước vừa chạy; trả về tải thật của bước đó."""
        if run.t == 0 or self._prev_x is None:
            return None
        lam = float(run.data.window(run.t - 1, run.t)[0])
        if self.gamma is not None and np.isfinite(lam):
            sid = run.data.series.series_id
            a_star = 1.0 - self.base_level
            a = self._alpha.get(sid, a_star)
            err = 1.0 if lam > self._prev_x else 0.0
            self._alpha[sid] = float(np.clip(a + self.gamma * (a_star - err), 0.005, 0.5))
        return lam

    def quantile_path(self, run, H: int) -> np.ndarray:
        p50, p90 = self.f.predict(run, H)
        p50 = np.asarray(p50, dtype=float)
        k = z_ratio(self.level(run)) if self.gamma is not None else self.k
        return np.maximum(0.0, p50 + k * (np.asarray(p90, dtype=float) - p50))

    def act(self, run):
        lam_prev = self._observe_last(run)
        missed = lam_prev is not None and self._prev_x is not None and lam_prev > self._prev_x
        x = self.quantile_path(run, self.lead + 1)
        self._prev_x = float(x[0])
        L = float(np.nanmax(x))
        if self.react is not None and missed:
            L = max(L, self.react * lam_prev)
        p = run.scn.profile
        return int(Q.c_need(L * self.burst, p.capacity, p.rho_sla))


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
            from nfvscale.forecast import make_forecaster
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
        own_f = inner.f if isinstance(inner, ForecastPolicy) else None
        self.filter = ScaleInFilter(mods, own_f, forecast_model)
        if isinstance(inner, TunedForecast):
            self.filter.path = inner.quantile_path
        elif isinstance(inner, ForecastPolicy):
            self.filter.path = lambda run, H, f=inner: _quantile(f, run, H)

    def reset(self, run):
        self.inner.reset(run)
        self.filter.reset(run)
        if isinstance(self.inner, ForecastPolicy):
            self.filter.burst = self.inner.burst

    def act(self, run):
        return self.filter.apply(run, self.inner.act(run))


def _quantile(f: ForecastPolicy, run, H: int) -> np.ndarray:
    p50, p90 = f.f.predict(run, H)
    p50 = np.asarray(p50, dtype=float)
    return np.maximum(0.0, p50 + f.k * (np.asarray(p90, dtype=float) - p50))


SARATE_MODS = {"aci", "b", "react"}


def make_tuned(base_spec: str, mod_text: str, make_base) -> Policy:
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
