"""Kiểu báo cáo generalization. TN5: institution chưa thấy (unseen) so với institution dùng để train."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from nfvscale.exp.reports.common import Section, base_run, load_summary, md_table, pct, step_dir


def report(exp_dir: Path, out: Path, name: str) -> Section:
    sec = Section()
    runs = {}
    for sid in ("train", "unseen"):
        d = step_dir(exp_dir, "evaluate", sid)
        runs[sid] = load_summary(base_run(d))[0]
    a, b = runs["train"], runs["unseen"]
    pols = [p for p in a.index if p in b.index]
    tab = pd.DataFrame({
        "policy": pols,
        "V̄ train": [pct(a.at[p, "violation_rate"]) for p in pols],
        "V̄ unseen": [pct(b.at[p, "violation_rate"]) for p in pols],
        "chênh V̄ (điểm %)": [f"{100 * (b.at[p, 'violation_rate'] - a.at[p, 'violation_rate']):+.2f}" for p in pols],
    })
    if "gap_to_oracle" in a and "gap_to_oracle" in b:
        tab["đắt hơn oracle (train)"] = [f"{100 * a.at[p, 'gap_to_oracle']:+.0f} %" for p in pols]
        tab["đắt hơn oracle (unseen)"] = [f"{100 * b.at[p, 'gap_to_oracle']:+.0f} %" for p in pols]
    tab.to_csv(out / f"{name}.csv", index=False)
    sec.add("Instance-hours không so trực tiếp được giữa hai nhóm (quy mô institution khác nhau), nên chi phí so qua "
            "mức đắt hơn oracle của chính nhóm đó.", "", md_table(tab), "")
    return sec
