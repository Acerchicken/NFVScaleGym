"""Phần dùng chung của các kiểu báo cáo: đọc kết quả run-exp, định dạng số, bảng Markdown, khung hình."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from nfvscale.plotting import GRID, MUTED, hide_spines, pyplot
from nfvscale.rl.spec import is_rl


@dataclass
class Section:
    lines: list[str] = field(default_factory=list)
    files: list[Path] = field(default_factory=list)

    def add(self, *lines: str) -> None:
        self.lines += list(lines)


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    rows = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    rows += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


def pct(v: float, sd: float | None = None) -> str:
    return f"{100 * v:.2f} %" if sd is None else f"{100 * v:.2f} ± {100 * sd:.2f} %"


def num(v: float, sd: float | None = None) -> str:
    return f"{v:.2f}" if sd is None else f"{v:.2f} ± {sd:.2f}"


def load_summary(run_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """summary_mean.csv và summary_sd.csv do compare ghi (index = policy)."""
    m = pd.read_csv(run_dir / "summary_mean.csv", index_col=0)
    s = pd.read_csv(run_dir / "summary_sd.csv", index_col=0)
    return m, s


def step_record(exp_dir: Path, kind: str, step_id: str | None = None) -> dict:
    """Dòng của một bước trong manifest.json (thư mục kết quả, các biến thể đã chạy theo đúng thứ tự cấu hình)."""
    man = json.loads((exp_dir / "manifest.json").read_text(encoding="utf-8"))
    for st in man["steps"]:
        if st["kind"] == kind and (step_id is None or st["id"] == step_id):
            return st
    raise FileNotFoundError(f"{exp_dir.name}: chưa có bước {kind}{f' id={step_id}' if step_id else ''}")


def step_dir(exp_dir: Path, kind: str, step_id: str | None = None) -> Path:
    return Path(step_record(exp_dir, kind, step_id)["dir"])


def variant_runs(d: Path) -> list[tuple[str, Path]]:
    """Các biến thể của một bước evaluate, theo thứ tự trong file cấu hình."""
    man = json.loads((d.parent / "manifest.json").read_text(encoding="utf-8"))
    runs = next((st.get("runs", {}) for st in man["steps"] if st["dir"] == str(d)), {})
    out = [(label, Path(p)) for label, p in runs.items() if (Path(p) / "summary_mean.csv").exists()]
    return out or sorted((p.name, p) for p in d.iterdir() if (p / "summary_mean.csv").exists())


def base_run(d: Path) -> Path:
    """Thư mục kết quả chính của một bước evaluate: biến thể base, không có thì biến thể đầu tiên."""
    runs = variant_runs(d)
    return dict(runs).get("base") or runs[0][1]


def variant_frame(d: Path) -> pd.DataFrame:
    rows = []
    for label, run in variant_runs(d):
        m, _ = load_summary(run)
        for p in m.index:
            rows.append({"variant": label, "policy": p, **m.loc[p].to_dict()})
    return pd.DataFrame(rows)


def family(policy: str) -> str:
    """Họ policy để nối các mức tham số trên hình Pareto: hpa:0.7 -> hpa, fcast:tft_q:p70 -> fcast:tft_q,
    ppo:fcast:tft_q@wv20 -> ppo:fcast:tft_q, ppo:fcast:tft_q@margin_wv5 -> ppo:fcast:tft_q@margin
    (nhãn wv<số> ở cuối là mức w_v; phần nhãn còn lại là một biến thể riêng, vẽ thành đường riêng)."""
    if is_rl(policy):
        base, _, tag = policy.partition("@")
        variant = re.sub(r"(^|_)wv[\d.]+$", "", tag)
        return f"{base}@{variant}" if variant else base
    if policy.startswith("fcast:"):
        return ":".join(policy.split(":")[:2])
    return policy.split(":")[0]


def new_fig(n: int = 1, w: float = 6.4, h: float = 4.2):
    """Hàng n khung vẽ cùng kiểu: lưới nhạt, không viền trên và phải."""
    fig, axes = pyplot().subplots(1, n, figsize=(w * n, h), dpi=130, squeeze=False)
    for ax in axes[0]:
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=8, colors=MUTED)
        hide_spines(ax, "top", "right")
    return fig, list(axes[0])


def policy_table(m: pd.DataFrame, s: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for p in m.index:
        row = {"policy": p, "vi phạm V̄": pct(m.at[p, "violation_rate"], s.at[p, "violation_rate"]),
               "instance-hours/ngày": num(m.at[p, "inst_hours"], s.at[p, "inst_hours"]),
               "lần scale/ngày": num(m.at[p, "scale_actions"]),
               "over-prov O": pct(m.at[p, "over_prov"]), "under-prov U": pct(m.at[p, "under_prov"])}
        if "gap_to_oracle" in m:
            row["đắt hơn oracle"] = f"{100 * m.at[p, 'gap_to_oracle']:+.0f} %"
        rows.append(row)
    return pd.DataFrame(rows)
