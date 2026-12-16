"""Kiểu báo cáo forecast. TN1: bảng MAE, pinball, cov90 của các forecaster; calendar feature giúp bao nhiêu."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from nfvscale.exp.reports.common import Section, md_table, new_fig, step_dir
from nfvscale.forecast.bench import checks
from nfvscale.plotting import INK, PALETTE, save


def report(exp_dir: Path, out: Path, name: str) -> Section:
    sec = Section()
    d = step_dir(exp_dir, "forecast_bench")
    csv = next(d.glob("bench_*.csv"))
    res = pd.read_csv(csv)
    res.to_csv(out / f"{name}.csv", index=False)
    split = csv.stem.split("_", 1)[1]
    sec.add(f"Tập {split}. MAE, pinball90, width tính theo số instance; cov90 mong muốn khoảng 90 %.", "")
    for g in ("all", "unseen"):
        t = res[res["series"] == g].sort_values("MAE")
        if t.empty:
            continue
        show = t[["model", "n", "MAE", "MAE_h1", "pinball90", "cov90", "width"]].copy()
        for c in ("MAE", "MAE_h1", "pinball90", "width"):
            show[c] = show[c].map(lambda v: f"{v:.3f}")
        show["cov90"] = show["cov90"].map(lambda v: f"{v:.1%}")
        sec.add(f"**Nhóm institution: {g}**", "", md_table(show), "")
    sec.add(*[f"- {msg}" for _, msg in checks(res)], "")

    t = res[res["series"] == "all"].sort_values("MAE")
    fig, (a1, a2) = new_fig(2, 5.2, 3.8)
    y = np.arange(len(t))
    a1.barh(y, t["MAE"], color=PALETTE[0], height=0.6)
    a2.barh(y, t["pinball90"], color=PALETTE[1], height=0.6)
    for ax, title in ((a1, "MAE (instance)"), (a2, "pinball90 (instance)")):
        ax.set_yticks(y, t["model"])
        ax.invert_yaxis()
        ax.set_title(title, fontsize=10, color=INK, loc="left")
    sec.files.append(save(fig, out / f"{name}.png"))

    try:
        ex = step_dir(exp_dir, "forecast_explain")
    except FileNotFoundError:
        return sec
    rows = []
    for f in sorted(ex.glob("explain_*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        rows.append({"model": f.stem.removeprefix("explain_"), "weight calendar (nhìn lại)":
                     f"{r['calendar_weight']['encoder']:.0%}", "weight calendar (bước tới)":
                     f"{r['calendar_weight']['decoder']:.0%}",
                     "biến quan trọng nhất (nhìn lại)": next(iter(r["encoder"])),
                     "attention lớn nhất ở lag": r["attention_top_lag"]})
        if f.with_suffix(".png").exists():
            sec.files.append(Path(shutil.copy(f.with_suffix(".png"), out / f"{name}_{f.stem}.png")))
    if rows:
        sec.add("**Độ quan trọng của biến (TFT)**", "", md_table(pd.DataFrame(rows)), "")
    return sec
