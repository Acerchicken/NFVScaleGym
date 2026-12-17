"""Simulator một VNF co giãn ngang, chạy theo từng bước của dữ liệu (10 phút ở scenario A).

Mỗi bước:
  1. Đầu bước nhận lệnh: muốn tổng cộng bao nhiêu instance (target), hoặc thêm/bớt bao nhiêu (delta).
     Tổng bị cắt về [c_min, c_max]. Thêm: instance mới bắt đầu khởi động, mỗi cái bốc một thời gian d_i.
     Bớt: hủy trước các instance đang khởi động (cái mới đặt nhất trước), rồi mới bớt instance đang chạy.
  2. Chia bước thành từng phút. Phút k có tải lam_k = lam_tb x g_k (CT8) và số instance phục vụ
     c_k = số sẵn sàng + phần phút mà instance mới đã khởi động xong (CT7).
  3. Mỗi phút tính utilization (CT3), p95 (CT4), tỉ lệ bỏ (CT6). Phút vi phạm khi p95 > D hoặc bỏ quá max_drop
     (UPF: khi utilization > ngưỡng CPU). V = số phút vi phạm / số phút.
  4. Tính tiền (CT9): mọi instance đang chạy hoặc đang khởi động tính trọn bước, instance bị bớt tính thêm drain_s.

Giả định: bộ cân bằng tải chia tải đều cho các instance; instance mới xong khởi động giữa phút thì
được tính một phần phút đó (năng lực trung bình).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from nfvscale.profiles import LN20, VNFProfile
from nfvscale.sim.intrastep import IntraStep
from nfvscale.sim.startup import StartupSampler


@dataclass
class StepResult:
    t: int               # số thứ tự bước
    lam: float           # tải trung bình của bước
    target: int          # tổng số instance sau lệnh (đã cắt về [c_min, c_max])
    added: int
    removed: int
    c_ready: int         # instance sẵn sàng ở đầu bước
    c_starting: int      # instance đang khởi động ở đầu bước
    c_eff: float         # số instance phục vụ trung bình trong bước
    rho: float           # utilization trung bình = lam / (c_eff x mu)
    rho_peak: float      # utilization cao nhất trong các phút
    p95_ms: float        # p95 trễ cao nhất trong các phút (inf nếu có phút quá tải)
    drop: float          # tỉ lệ tải bị bỏ trong cả bước
    V: float             # tỉ lệ phút vi phạm SLA, 0..1
    arrived: float       # lượng tải đến trong bước (gói hoặc phiên x giây)
    served: float
    dropped: float
    inst_hours: float    # instance-hours bị tính tiền trong bước
    cost: float          # USD
    vm_startup: float = 0.0  # phần V do instance mới chưa khởi động xong (xem Simulator.step)
    vm_under: float = 0.0    # phần V do tải trung bình bước vượt mức an toàn của số instance đã lệnh (cấp thiếu)
    vm_burst: float = 0.0    # phần V do đỉnh từng phút, dù tải trung bình bước vẫn vừa

    def as_dict(self) -> dict:
        return asdict(self)


class Simulator:
    def __init__(self, profile: VNFProfile, step_s: int, intrastep: IntraStep | None = None,
                 c_min: int = 1, c_max: int = 40, seed: int = 0,
                 mu_scale: float = 1.0, startup_scale: float = 1.0, sub_s: int = 60):
        self.profile, self.step_s = profile, int(step_s)
        self.k = max(1, self.step_s // sub_s)
        self.intrastep = intrastep or IntraStep.flat(self.k)
        if self.intrastep.enabled and self.intrastep.k != self.k:
            raise ValueError(f"Khung dao động có {self.intrastep.k} phút nhưng bước có {self.k} phút")
        self.c_min, self.c_max = int(c_min), int(c_max)
        self.mu = profile.capacity * mu_scale
        self.startup_scale = startup_scale
        self.reset(self.c_min, seed)

    # ------------------------------------------------------------------ trạng thái
    def reset(self, c0: int, seed: int | None = None) -> None:
        """Bắt đầu với c0 instance đã sẵn sàng. Cùng seed thì cùng chuỗi dao động và cùng startup time."""
        if seed is not None:
            s_start, s_intra = np.random.SeedSequence(seed).spawn(2)
            # hai nguồn ngẫu nhiên riêng: chuỗi dao động không phụ thuộc policy đã thêm bao nhiêu instance
            self._startup = StartupSampler(self.profile.startup, np.random.default_rng(s_start), self.startup_scale)
            self._rng_intra = np.random.default_rng(s_intra)
        self.ready = int(np.clip(c0, self.c_min, self.c_max))
        self.pending = np.zeros(0)  # số giây còn lại đến khi sẵn sàng, tính từ đầu bước hiện tại
        self.t = 0

    @property
    def c_total(self) -> int:
        return self.ready + len(self.pending)

    def _minute_sla(self, lam_k: np.ndarray, c_k: np.ndarray):
        """Utilization (CT3), tỉ lệ bỏ (CT6), p95 (CT4) và cờ vi phạm của từng phút."""
        cap_k = c_k * self.mu
        with np.errstate(divide="ignore", invalid="ignore"):
            rho_k = np.where(c_k > 0, lam_k / cap_k, np.where(lam_k > 0, np.inf, 0.0))
            drop_k = np.where(lam_k > 0, np.maximum(0.0, lam_k - cap_k) / lam_k, 0.0)
            p95_k = np.where(rho_k < 1, self.profile.base_latency_ms
                             + 1000.0 * LN20 / (self.mu * (1.0 - np.minimum(rho_k, 1.0))), np.inf)
        viol_k = drop_k > self.profile.max_drop
        if self.profile.sla_kind == "utilization":
            viol_k |= rho_k > self.profile.sla_util_max
        else:
            viol_k |= p95_k > self.profile.sla_p95_ms
        return rho_k, drop_k, p95_k, viol_k

    # ------------------------------------------------------------------ một bước
    def step(self, lam: float, target: int | None = None, delta: int | None = None,
             g: np.ndarray | None = None) -> StepResult:
        """g: hệ số dao động từng phút đã bốc sẵn (để mọi policy gặp cùng một chuỗi); None thì tự bốc."""
        if (target is None) == (delta is None):
            raise ValueError("Truyền đúng một trong hai: target (tổng số instance) hoặc delta (thêm/bớt)")
        want = int(target if target is not None else self.c_total + delta)
        want = int(np.clip(want, self.c_min, self.c_max))
        added = removed = 0  # removed: số instance đang chạy bị bớt (bị tính thêm drain_s)
        if want > self.c_total:
            added = want - self.c_total
            self.pending = np.concatenate([self.pending, self._startup.sample(added)])
        elif want < self.c_total:
            cut = self.c_total - want
            n_cancel = min(cut, len(self.pending))
            if n_cancel:
                self.pending = self.pending[:len(self.pending) - n_cancel]  # hủy cái đặt sau cùng trước
            removed = cut - n_cancel
            self.ready -= removed

        c_ready0, c_start0 = self.ready, len(self.pending)
        lam = float(lam) if np.isfinite(lam) else 0.0
        dt = self.step_s / self.k
        g = self.intrastep.sample(self._rng_intra) if g is None else np.asarray(g, dtype=float)
        lam_k = max(lam, 0.0) * g

        edges = np.arange(self.k + 1) * dt
        if len(self.pending):
            frac = np.clip((edges[1:, None] - self.pending[None, :]) / dt, 0.0, 1.0)  # (k, n_pending)
            c_k = self.ready + frac.sum(axis=1)
        else:
            c_k = np.full(self.k, float(self.ready))

        rho_k, drop_k, p95_k, viol_k = self._minute_sla(lam_k, c_k)
        # Chẩn đoán phút vi phạm (giai đoạn A): nếu mọi instance đã lệnh đều sẵn sàng ngay từ đầu bước thì có còn vi phạm?
        #   không   -> do instance mới chưa khởi động xong (vm_startup)
        #   có, và tải TRUNG BÌNH bước đã vượt mức an toàn rho_SLA của số instance đó -> cấp thiếu (vm_under)
        #   có, nhưng tải trung bình vẫn vừa -> do đỉnh từng phút trong bước (vm_burst)
        # Ba phần cộng lại đúng bằng V vì ít instance hơn thì chỉ có thể vi phạm nhiều hơn.
        c_full = float(self.ready + len(self.pending))
        viol_full = self._minute_sla(lam_k, np.full(self.k, c_full))[3]
        mean_over = c_full <= 0 or lam / (c_full * self.mu) > self.profile.rho_sla
        vm_startup = float((viol_k & ~viol_full).mean())
        vm_under = float(viol_full.mean()) if mean_over else 0.0
        vm_burst = 0.0 if mean_over else float(viol_full.mean())

        arrived = float(lam_k.sum() * dt)
        dropped = float((lam_k * drop_k).sum() * dt)
        billed_s = (self.ready + len(self.pending)) * self.step_s + removed * self.profile.drain_s
        inst_hours = billed_s / 3600.0
        c_eff = float(c_k.mean())
        res = StepResult(
            t=self.t, lam=lam, target=want, added=added, removed=removed,
            c_ready=c_ready0, c_starting=c_start0, c_eff=c_eff,
            rho=float(lam / (c_eff * self.mu)) if c_eff > 0 else (np.inf if lam > 0 else 0.0),
            rho_peak=float(rho_k.max()), p95_ms=float(p95_k.max()), drop=dropped / arrived if arrived > 0 else 0.0,
            V=float(viol_k.mean()), arrived=arrived, served=arrived - dropped, dropped=dropped,
            inst_hours=inst_hours, cost=inst_hours * self.profile.price_per_hour,
            vm_startup=vm_startup, vm_under=vm_under, vm_burst=vm_burst,
        )

        # chi tiết từng phút của bước vừa chạy, chỉ để hiển thị (lệnh demo)
        self.minutes = {"lam": lam_k, "c": c_k, "rho": rho_k, "drop": drop_k, "p95_ms": p95_k, "viol": viol_k,
                        "ready": self.ready, "startup_s": self.pending.copy()}

        # sang bước sau: instance khởi động xong thì chuyển sang sẵn sàng
        self.pending = self.pending - self.step_s
        done = self.pending <= 0
        self.ready += int(done.sum())
        self.pending = self.pending[~done]
        self.t += 1
        return res


def summarize(results: list[StepResult]) -> dict:
    """Gộp một episode: tỉ lệ vi phạm (CT14), packet loss, instance-hours (CT9), chi phí."""
    if not results:
        return {}
    arrived = sum(r.arrived for r in results)
    dropped = sum(r.dropped for r in results)
    V = np.array([r.V for r in results])
    return {
        "steps": len(results),
        "violation_rate": float(V.mean()),
        "violating_steps": float((V > 0).mean()),
        "drop_rate": dropped / arrived if arrived > 0 else 0.0,
        "inst_hours": float(sum(r.inst_hours for r in results)),
        "cost_usd": float(sum(r.cost for r in results)),
        "mean_instances": float(np.mean([r.c_ready + r.c_starting for r in results])),
        "mean_rho": float(np.mean([r.rho for r in results if np.isfinite(r.rho)] or [np.nan])),
        "scale_actions": int(sum(1 for r in results if r.added or r.removed)),
    }
