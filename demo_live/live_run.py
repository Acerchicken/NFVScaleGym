"""Adapter LiveEpisodeRun: giữ nguyên giao diện EpisodeRun của NFVScaleGym nhưng ghi nhận
số liệu ĐO THẬT từ cụm Docker Firewall + Traffic Generator để các policy (HPA, TFT, PPO) dùng trực tiếp.
"""
from __future__ import annotations

import numpy as np

from nfvscale.env.episode import DayData, _stable_hash
from nfvscale.scenario import Scenario
from nfvscale.sim import queueing as Q
from nfvscale.sim.engine import StepResult
from nfvscale.sim.intrastep import IntraStep


class LiveSimProxy:
    """Bản thay thế gọn cho Simulator: báo số container ready/starting thật từ Docker."""

    def __init__(self, c0: int, k: int, mu: float):
        self.ready = int(c0)
        self.pending = np.zeros(0, dtype=float)
        self.k = int(k)
        self.mu = float(mu)

    @property
    def c_total(self) -> int:
        return self.ready + len(self.pending)

    def sync(self, ready: int, pending_s: list[float]) -> None:
        self.ready = int(ready)
        self.pending = np.asarray(pending_s, dtype=float)


class LiveEpisodeRun:
    """Tương thích 100% với Policy.reset(run) / Policy.act(run) / observe(run, ...) / LiveForecaster."""

    def __init__(self, scn: Scenario, data: DayData, intra: IntraStep, seed: int = 0, c0: int | None = None):
        self.scn = scn
        self.data = data
        self.intra = intra
        self.seed = seed
        self.mu_scale = 1.0
        self.startup_scale = 1.0

        p = scn.profile
        ss = np.random.SeedSequence([seed, _stable_hash(data.key)])
        _, s_g = ss.spawn(2)
        k = max(1, scn.step_s // 60)
        rng_g = np.random.default_rng(s_g)
        self.G = (
            np.stack([intra.sample(rng_g) for _ in range(data.steps)])
            if intra.enabled
            else np.ones((data.steps, k))
        )
        c_init = c0 if c0 is not None else int(
            np.clip(Q.c_need(data.lam[0], p.capacity, p.rho_sla), data.series.c_min, data.series.c_max)
        )
        self.sim = LiveSimProxy(c_init, k=k, mu=p.capacity)
        self.c_initial = c_init
        self.t = 0
        self.results: list[StepResult] = []

    @property
    def done(self) -> bool:
        return self.t >= self.data.steps

    def c_star(self) -> np.ndarray:
        """Số instance thật sự cần theo lý thuyết ở mỗi bước (giống EpisodeRun.c_star)."""
        p = self.scn.profile
        peak = self.data.lam * self.G.max(axis=1)
        return np.maximum(Q.c_need(peak, p.capacity, p.rho_sla), self.data.series.c_min)

    def fast_forward_history(self, start_step: int) -> None:
        """Điền lịch sử bước 0..start_step-1 (trước giờ bắt đầu demo) để policy & RL có trạng thái ấm."""
        p = self.scn.profile
        c_min, c_max = self.data.series.c_min, self.data.series.c_max
        prev_target = self.c_initial
        for t in range(start_step):
            lam = float(self.data.lam[t])
            target = int(np.clip(Q.c_need(lam * float(self.G[t].max()), p.capacity, p.rho_sla), c_min, c_max))
            rho = lam / max(1e-9, target * p.capacity)
            r = StepResult(
                t=t,
                lam=lam,
                target=target,
                added=max(0, target - prev_target),
                removed=max(0, prev_target - target),
                c_ready=prev_target,
                c_starting=0,
                c_eff=float(target),
                rho=float(rho),
                rho_peak=float(rho * float(self.G[t].max())),
                p95_ms=float(p.base_latency_ms + 1.5),
                drop=0.0,
                V=0.0,
                arrived=lam * self.scn.step_s,
                served=lam * self.scn.step_s,
                dropped=0.0,
                inst_hours=target * self.scn.step_s / 3600.0,
                cost=target * self.scn.step_s / 3600.0 * p.price_per_hour,
            )
            self.results.append(r)
            prev_target = target
        self.t = start_step
        self.sim.sync(prev_target, [])
        self.c_initial = prev_target

    def record_real_step(
        self,
        lam: float,
        target: int,
        added: int,
        removed: int,
        c_ready0: int,
        c_start0: int,
        c_eff: float,
        rho_measured: float,
        p95_ms: float,
        drop: float,
        viol_frac: float,
        sent: int,
        dropped_pkts: int,
        ready_end: int,
        pending_end: list[float],
    ) -> StepResult:
        """Ghi nhận kết quả ĐO THẬT của bước hiện tại và tiến t += 1."""
        p = self.scn.profile
        inst_h = (target * self.scn.step_s + removed * p.drain_s) / 3600.0
        r = StepResult(
            t=self.t,
            lam=float(lam),
            target=int(target),
            added=int(added),
            removed=int(removed),
            c_ready=int(c_ready0),
            c_starting=int(c_start0),
            c_eff=float(max(0.1, c_eff)),
            rho=float(rho_measured),
            rho_peak=float(rho_measured),
            p95_ms=float(p95_ms),
            drop=float(drop),
            V=float(viol_frac),
            arrived=float(sent),
            served=float(max(0, sent - dropped_pkts)),
            dropped=float(dropped_pkts),
            inst_hours=float(inst_h),
            cost=float(inst_h * p.price_per_hour),
        )
        self.results.append(r)
        self.t += 1
        self.sim.sync(ready_end, pending_end)
        return r
