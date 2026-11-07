"""Lệnh plot-day: một ngày của một institution, mỗi policy một đường số instance, so với nhu cầu thật."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def plot_day(run_dir: Path, day: str, series: str | None = None) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    st = pd.read_parquet(run_dir / "steps.parquet")
    st = st[st["day"] == str(pd.Timestamp(day).date())]
    if st.empty:
        have = sorted(pd.read_parquet(run_dir / "steps.parquet", columns=["day"])["day"].unique())
        raise ValueError(f"Không có ngày {day} trong kết quả. Có từ {have[0]} đến {have[-1]}")
    if series is None:  # mặc định: institution có tải lớn nhất ngày đó
        series = st.groupby("series_id")["lam"].mean().idxmax()
    st = st[st["series_id"] == series]
    pols = list(dict.fromkeys(st["policy"]))
    first = st[st["policy"] == pols[0]].sort_values("t")
    step_h = 24 / len(first)
    x = first["t"].to_numpy() * step_h

    fig, (ax, bx) = plt.subplots(2, 1, figsize=(10, 6.5), dpi=120, sharex=True,
                                 gridspec_kw={"height_ratios": [3, 1.3]})
    ax.fill_between(x, first["lam"] / meta["mu"], step="post", alpha=0.15, color="grey",
                    label="tải ÷ μ (instance chạy đầy 100 %)")
    ax.step(x, first["c_star"], where="post", color="black", ls="--", lw=1.2, label="c* cần thật (oracle, ρ_SLA)")
    for p in pols:
        d = st[st["policy"] == p].sort_values("t")
        ax.step(x, d["target"], where="post", lw=1.4, label=f"{p}: số instance cấp")
        bx.step(x, 100 * d["V"].to_numpy(), where="post", lw=1.2, label=p)
    ax.set_ylabel("số instance")
    ax.set_title(f"{meta['scenario']}: {series}, ngày {day} (seed {meta['seeds'][0]})", fontsize=10)
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    bx.set_ylabel("vi phạm V (%)")
    bx.set_xlabel("giờ trong ngày (UTC)")
    bx.set_xticks(np.arange(0, 25, 3))
    bx.grid(alpha=0.3)
    fig.tight_layout()
    out = run_dir / "plots" / f"day_{pd.Timestamp(day):%Y-%m-%d}_{series}.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out
