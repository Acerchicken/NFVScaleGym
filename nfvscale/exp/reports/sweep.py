"""Kiểu báo cáo sweep. TN3: V và chi phí theo một tham số (startup time); lợi ích của dự báo so với hpa."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from nfvscale.exp.reports.common import Section, md_table, new_fig, num, pct, step_dir, variant_frame
from nfvscale.plotting import MUTED, PALETTE, save


def report(exp_dir: Path, out: Path, name: str) -> Section:
    sec = Section()
    df = variant_frame(step_dir(exp_dir, "evaluate"))
    m = df["variant"].str.extract(r"^(\w+)=([-\d.e]+)$")
    key = m[0].dropna().iloc[0]
    df["x"] = m[1].astype(float)
    if key == "startup_s":
        df["x"] = df["x"] / 60.0
    xlabel = "startup time trung vị (phút)" if key == "startup_s" else key
    df = df.sort_values(["policy", "x"])
    df.to_csv(out / f"{name}.csv", index=False)
    fig, (a1, a2) = new_fig(2, 5.4, 3.9)
    for i, (p, g) in enumerate(df.groupby("policy", sort=False)):
        c = PALETTE[i % len(PALETTE)]
        a1.plot(g["x"], 100 * g["violation_rate"], "o-", color=c, label=p, lw=1.8, ms=4)
        a2.plot(g["x"], g["inst_hours"], "o-", color=c, label=p, lw=1.8, ms=4)
    a1.set_ylabel("vi phạm SLA (% thời gian)", fontsize=9, color=MUTED)
    a2.set_ylabel("instance-hours mỗi ngày", fontsize=9, color=MUTED)
    for ax in (a1, a2):
        ax.set_xlabel(xlabel, fontsize=9, color=MUTED)
    a1.legend(fontsize=7, frameon=False)
    sec.files.append(save(fig, out / f"{name}.png"))
    piv_v = df.pivot(index="x", columns="policy", values="violation_rate")
    piv_c = df.pivot(index="x", columns="policy", values="inst_hours")
    show = pd.DataFrame({xlabel: [f"{x:g}" for x in piv_v.index]})
    for p in piv_v.columns:
        show[f"{p} V̄"] = [pct(v) for v in piv_v[p]]
        show[f"{p} inst-h"] = [num(v) for v in piv_c[p]]
    sec.add(md_table(show), "")
    fc = [p for p in piv_v.columns if p.startswith("fcast:")]
    if "hpa" in piv_v.columns and fc:
        f = fc[0]
        gain = pd.DataFrame({xlabel: [f"{x:g}" for x in piv_v.index],
                             f"V̄ hpa - V̄ {f} (điểm %)": [f"{100 * v:+.2f}" for v in piv_v["hpa"] - piv_v[f]],
                             f"inst-h hpa - {f}": [f"{v:+.2f}" for v in piv_c["hpa"] - piv_c[f]]})
        sec.add(f"**Lợi ích của dự báo ({f}) so với hpa (dương = dự báo tốt hơn)**", "", md_table(gain), "")
    return sec
