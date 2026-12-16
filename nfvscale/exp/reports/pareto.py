"""Kiểu báo cáo pareto. TN4: đường Pareto chi phí - vi phạm của từng họ policy khi đổi tham số."""
from __future__ import annotations

from pathlib import Path

from nfvscale.exp.reports.common import (Section, base_run, family, load_summary, md_table,
                                         new_fig, policy_table, step_dir)
from nfvscale.plotting import MUTED, PALETTE, save


def report(exp_dir: Path, out: Path, name: str) -> Section:
    sec = Section()
    d = step_dir(exp_dir, "evaluate")
    run = base_run(d)
    m, s = load_summary(run)
    df = m[["violation_rate", "inst_hours"]].assign(family=[family(p) for p in m.index]).reset_index(names="policy")
    df.to_csv(out / f"{name}.csv", index=False)
    fig, (ax,) = new_fig(1, 7.2, 4.8)
    for i, (fam, g) in enumerate(df.groupby("family", sort=False)):
        g = g.sort_values("inst_hours")
        c = PALETTE[i % len(PALETTE)]
        ax.plot(g["inst_hours"], 100 * g["violation_rate"], "o-" if len(g) > 1 else "o", color=c, label=fam, ms=5)
        for _, r in g.iterrows():
            lab = r["policy"][len(fam):].lstrip(":@") or r["policy"]
            ax.annotate(lab, (r["inst_hours"], 100 * r["violation_rate"]), textcoords="offset points",
                        xytext=(4, 3), fontsize=7, color=MUTED)
    ax.set_xlabel("chi phí (instance-hours mỗi ngày)", fontsize=9, color=MUTED)
    ax.set_ylabel("vi phạm SLA (% thời gian)", fontsize=9, color=MUTED)
    ax.legend(fontsize=8, frameon=False)
    sec.files.append(save(fig, out / f"{name}.png"))
    sec.add("Mỗi điểm là một mức tham số, nối các mức của cùng một họ policy. Đường nằm thấp hơn và lệch trái hơn "
            "là tốt hơn (cùng chi phí mà ít vi phạm hơn).", "", md_table(policy_table(m, s)), "")
    return sec
