"""Lệnh evaluate: chạy các policy trên mọi ngày của một tập, với nhiều seed.

Mỗi (seed, institution, ngày) mọi policy gặp cùng tải, cùng intra-step fluctuation và cùng startup time,
nên khác biệt giữa các policy chỉ do cách quyết định.

Ghi ra <thư mục>/:
  episodes.csv   mỗi dòng một (policy, seed, institution, ngày) với các chỉ số của ngày đó
  steps.parquet  từng bước của seed đầu tiên (để vẽ bằng plot-day)
  meta.json      scenario, tập, policy, seed, tham số VNF profile, tham số đã ghi đè, commit git
"""
from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from nfvscale.env.episode import EpisodeRun, ScenarioData
from nfvscale.eval.stability import episode_stability
from nfvscale.paths import results_root
from nfvscale.policies import make_policy
from nfvscale.scenario import Scenario
from nfvscale.sim.engine import summarize
from nfvscale.stamp import stamp

P95_CAP_MS = 1000.0  # p95 vô cùng (quá tải) ghi thành 1 giây để còn tính trung vị


def default_out(scn: Scenario, split: str, which: str) -> Path:
    return results_root() / scn.name / (split if which == "train" else f"{split}_{which}")


def run_episode(scn: Scenario, dd, policy, intra, seed: int):
    run = EpisodeRun(scn, dd, intra, seed=seed)
    policy.reset(run)
    while not run.done:
        run.step(target=policy.act(run))
    return run


def episode_row(run: EpisodeRun, policy: str, seed: int) -> dict:
    res = run.results
    c_star = run.c_star().astype(float)
    prov = np.array([r.target for r in res], dtype=float)  # số instance đã cấp (đang chạy + đang khởi động)
    p95 = np.minimum(np.array([r.p95_ms for r in res]), P95_CAP_MS)
    s = summarize(res)
    return {
        "policy": policy, "seed": seed, "series_id": run.data.series.series_id, "day": run.data.day.date(),
        **s,
        "over_prov": float(np.maximum(0, prov - c_star).sum() / c_star.sum()),    # O (CT15)
        "under_prov": float(np.maximum(0, c_star - prov).sum() / c_star.sum()),   # U (CT15)
        "p95_ms_median": float(np.median(p95)),
        "filled_frac": run.data.filled_frac,
        **episode_stability(run),
    }


def step_frame(run: EpisodeRun, policy: str) -> pd.DataFrame:
    df = pd.DataFrame([r.as_dict() for r in run.results])
    df = df[["t", "lam", "target", "c_ready", "c_starting", "c_eff", "rho", "p95_ms", "drop", "V", "inst_hours",
             "vm_startup", "vm_under", "vm_burst"]]
    df.insert(0, "policy", policy)
    df.insert(1, "series_id", run.data.series.series_id)
    df.insert(2, "day", str(run.data.day.date()))
    df["c_star"] = run.c_star()
    return df


def first_days(days: list, n: int) -> list:
    """Chỉ giữ n ngày đầu của mỗi institution."""
    count: Counter = Counter()
    out = []
    for d in days:
        sid = d.series.series_id
        count[sid] += 1
        if count[sid] <= n:
            out.append(d)
    return out


def evaluate(scn: Scenario, policies: list[str], split: str = "val", seeds: list[int] | None = None,
             which: str = "train", max_days: int | None = None, out_dir: Path | None = None,
             log=print) -> Path:
    seeds = seeds or [0]
    out_dir = Path(out_dir) if out_dir else default_out(scn, split, which)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = ScenarioData(scn, which)
    days = data.days(split)
    if max_days:
        days = first_days(days, max_days)
    if not days:
        raise ValueError(f"Không có ngày nào dùng được trong tập {split}")
    intra = scn.make_intrastep()
    pols = [make_policy(p) for p in policies]
    log(f"{scn.name} / {split}: {len(data.series)} institution, {len(days)} ngày, {len(pols)} policy, "
        f"{len(seeds)} seed = {len(days) * len(pols) * len(seeds):,} episode")
    rows, frames = [], []
    t0 = time.time()
    for i, seed in enumerate(seeds):
        for dd in days:
            for pol in pols:
                run = run_episode(scn, dd, pol, intra, seed)
                rows.append(episode_row(run, pol.name, seed))
                if i == 0:
                    frames.append(step_frame(run, pol.name))
        log(f"  seed {seed} xong ({time.time() - t0:,.0f} s)")
    ep = pd.DataFrame(rows)
    ep.to_csv(out_dir / "episodes.csv", index=False)
    pd.concat(frames, ignore_index=True).to_parquet(out_dir / "steps.parquet", index=False)
    p = scn.profile
    meta = {"scenario": scn.name, "split": split, "series_group": which, "policies": policies, "seeds": seeds,
            "n_days": len(days), "profile": p.name, "mu": p.capacity, "rho_sla": p.rho_sla,
            "startup_median_s": p.startup.median_s, "sla_p95_ms": p.sla_p95_ms, "intrastep": intra.source,
            "intrastep_amplify": intra.amplify, "mu_scale": scn.mu_scale, "overrides": scn.overrides,
            "skipped_rule": "bỏ ngày có hơn 20 % ô thiếu đã điền", **stamp()}
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_dir
