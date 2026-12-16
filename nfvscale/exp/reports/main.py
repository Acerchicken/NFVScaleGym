"""Kiểu báo cáo main. TN2: bảng chính mọi policy (trung bình ± độ lệch qua seed), so từng ngày, Welch, hình Pareto."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from nfvscale.exp.reports.common import Section, base_run, load_summary, md_table, policy_table, step_dir


def report(exp_dir: Path, out: Path, name: str) -> Section:
    sec = Section()
    d = step_dir(exp_dir, "evaluate")
    run = base_run(d)
    m, s = load_summary(run)
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    tab = policy_table(m, s)
    tab.to_csv(out / f"{name}.csv", index=False)
    sec.add(f"Tập {meta['split']}, {meta['n_days']} ngày (institution x ngày), {len(meta['seeds'])} seed. "
            "Trung bình ± độ lệch chuẩn qua các seed.", "", md_table(tab), "")
    paired = pd.read_csv(run / "paired.csv")
    if len(paired):
        paired.to_csv(out / f"{name}_paired.csv", index=False)
        show = paired.copy()
        show["chênh"] = [f"{100 * c:+.2f} điểm %" if "vi phạm" in k else f"{c:+.2f}"
                         for c, k in zip(show["chênh"], show["chỉ số"])]
        for c in ("tốt hơn", "kém hơn"):
            show[c] = show[c].map(lambda v: f"{v:.0%}")
        show["p"] = show["p"].map(lambda v: f"{v:.2g}")
        sec.add("**So từng ngày với mốc (cùng institution, cùng ngày)**", "",
                md_table(show[["so sánh", "chỉ số", "chênh", "tốt hơn", "kém hơn", "p"]]), "")
    welch = pd.read_csv(run / "welch.csv")
    if len(welch) and len(meta["seeds"]) > 1:
        welch.to_csv(out / f"{name}_welch.csv", index=False)
        show = welch.copy()
        show["chênh"] = show["chênh"].map(lambda v: f"{v:+.4f}")
        show["p"] = show["p"].map(lambda v: f"{v:.2g}")
        sec.add("**Welch qua các seed (CT16), có ý nghĩa với policy RL vì mỗi seed là một lần train**", "",
                md_table(show[["so sánh", "chỉ số", "chênh", "p"]]), "")
    png = out / f"{name}_pareto.png"
    png.write_bytes((run / "pareto.png").read_bytes())
    sec.files.append(png)
    return sec
