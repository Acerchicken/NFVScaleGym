"""Kiểu báo cáo sensitivity. TN6: mỗi policy thay đổi ra sao khi μ, intra-step fluctuation, SLA khác giả định."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from nfvscale.exp.reports.common import Section, md_table, new_fig, pct, step_dir, variant_frame
from nfvscale.plotting import MUTED, PALETTE, save


def report(exp_dir: Path, out: Path, name: str) -> Section:
    sec = Section()
    df = variant_frame(step_dir(exp_dir, "evaluate"))
    df.to_csv(out / f"{name}.csv", index=False)
    labels = list(dict.fromkeys(df["variant"]))
    pols = list(dict.fromkeys(df["policy"]))
    V = df.pivot(index="policy", columns="variant", values="violation_rate").loc[pols, labels]
    show = V.map(lambda v: pct(v)).reset_index()
    sec.add("**Vi phạm V̄ theo từng giả định**", "", md_table(show), "")
    if "gap_to_oracle" in df:
        G = df.pivot(index="policy", columns="variant", values="gap_to_oracle").loc[pols, labels]
        sec.add("**Đắt hơn oracle (cùng giả định)**", "", md_table(G.map(lambda v: f"{100 * v:+.0f} %").reset_index()), "")
    fig, (ax,) = new_fig(1, max(6.4, 1.1 * len(labels) + 2), 4.2)
    w = 0.8 / max(1, len(pols))
    x = np.arange(len(labels))
    for i, p in enumerate(pols):
        ax.bar(x + i * w - 0.4 + w / 2, 100 * V.loc[p].to_numpy(), w, color=PALETTE[i % len(PALETTE)], label=p)
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("vi phạm SLA (% thời gian)", fontsize=9, color=MUTED)
    ax.legend(fontsize=7, frameon=False)
    sec.files.append(save(fig, out / f"{name}.png"))
    return sec
