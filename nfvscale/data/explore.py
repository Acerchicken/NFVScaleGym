"""Khám phá dữ liệu theo một VNF profile: mỗi chuỗi cần bao nhiêu máy, chuỗi nào đủ điều kiện làm scenario.

Công thức (mỗi chuỗi):
  P99     = mức tải mà 99 % thời gian không vượt quá (bỏ 1 % cao nhất, tránh vài đỉnh lạ chi phối)
  c_peak  = trần( P99 / (mu * rho) )
            mu  = năng lực một máy (gói/giây), ví dụ 13.000
            rho = tải mục tiêu mỗi máy, ví dụ 0,8 (chạy 80 % công suất)
  Ví dụ: P99 = 250.000 pps -> 250.000 / (13.000 * 0,8) = 24,04 -> c_peak = 25 máy.
  c_mean  = trần( trung bình / (mu * rho) )
  daily_acf = tương quan của chuỗi với chính nó lùi 1 ngày (gần 1 = lặp lại theo ngày rõ, dễ dự báo)
Chuỗi "đạt" khi: min_instances <= c_peak <= max_instances, thiếu <= 5 %, và validate không báo ERROR.
"""
from __future__ import annotations

import base64
import io
import json
import math
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd

from nfvscale.paths import processed_dir, results_root
from nfvscale.profiles import VNFProfile

MAX_MISSING = 0.05


def _acf(x: np.ndarray, lag: int) -> float:
    if lag <= 0 or len(x) <= lag + 2:
        return float("nan")
    a, b = x[:-lag], x[lag:]
    ok = ~(np.isnan(a) | np.isnan(b))
    if ok.sum() < 10 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return float("nan")
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def summarize(df: pd.DataFrame, meta: dict, prof: VNFProfile, levels: dict[str, str] | None = None) -> pd.DataFrame:
    unit_cap = prof.capacity * prof.rho_target
    lag = int(round(86400 / int(meta["step_s"])))
    rows = []
    for sid, g in df.groupby("series_id", sort=True, observed=True):
        x = g["load"].to_numpy(dtype="float64")
        valid = x[~np.isnan(x)]
        miss = float(np.isnan(x).mean())
        if len(valid) == 0:
            rows.append({"series_id": sid, "missing_frac": 1.0, "eligible": False})
            continue
        mean, p50, p99, mx = valid.mean(), np.percentile(valid, 50), np.percentile(valid, 99), valid.max()
        c_peak = math.ceil(p99 / unit_cap) if p99 > 0 else 0
        c_mean = math.ceil(mean / unit_cap) if mean > 0 else 0
        level = (levels or {}).get(sid, "OK")
        rows.append({
            "series_id": sid,
            "missing_frac": round(miss, 4),
            "mean": round(mean, 1), "p50": round(p50, 1), "p99": round(p99, 1), "max": round(mx, 1),
            "p99_over_mean": round(p99 / mean, 2) if mean > 0 else float("nan"),
            "c_mean": c_mean, "c_peak": c_peak,
            "daily_acf": round(_acf(x, lag), 3),
            "validate": level,
            "eligible": bool(prof.min_instances <= c_peak <= prof.max_instances
                             and miss <= MAX_MISSING and level != "ERROR"),
        })
    return pd.DataFrame(rows)


def _fig_to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _plots(df: pd.DataFrame, summ: pd.DataFrame, meta: dict, prof: VNFProfile) -> list[tuple[str, str]]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figs = []
    s = summ.dropna(subset=["c_peak"]) if "c_peak" in summ else summ.iloc[0:0]
    if len(s):
        fig, ax = plt.subplots(figsize=(8, 3.2))
        vals = s["c_peak"].clip(lower=1)
        bins = np.unique(np.logspace(0, np.log10(max(vals.max(), 2)) + 0.05, 30).astype(int))
        ax.hist(vals, bins=bins, color="#4a78b5")
        ax.axvspan(prof.min_instances, prof.max_instances, color="#2e9e5b", alpha=0.15,
                   label=f"vùng đạt {prof.min_instances}-{prof.max_instances} máy")
        ax.set_xscale("log")
        ax.set_xlabel("số máy cần lúc cao điểm (c_peak)")
        ax.set_ylabel("số chuỗi")
        ax.legend()
        figs.append(("Phân bố số máy cần lúc cao điểm", _fig_to_b64(fig)))
        plt.close(fig)

    pick = s[s["eligible"]] if "eligible" in s and s["eligible"].any() else s
    if len(pick):
        pick = pick.sort_values("c_peak")
        chosen = pick.iloc[[0, len(pick) // 2, len(pick) - 1]]["series_id"].unique()
        week = int(round(7 * 86400 / int(meta["step_s"])))
        for sid in chosen:
            g = df[df["series_id"] == sid]
            g = g.iloc[len(g) // 2: len(g) // 2 + week]
            fig, ax = plt.subplots(figsize=(8, 2.8))
            ax.plot(g["t"], g["load"], lw=0.8, color="#4a78b5")
            ax2 = ax.twinx()
            ax2.set_ylim(np.array(ax.get_ylim()) / (prof.capacity * prof.rho_target))
            ax2.set_ylabel("số máy cần")
            ax.set_ylabel(meta["load_unit"])
            fig.autofmt_xdate()
            figs.append((f"{sid}: một tuần giữa chuỗi", _fig_to_b64(fig)))
            plt.close(fig)
    return figs


def write_report(out: Path, dataset: str, meta: dict, prof: VNFProfile, summ: pd.DataFrame, figs) -> Path:
    n_ok = int(summ["eligible"].sum())
    rows = summ.sort_values("c_peak", na_position="last") if "c_peak" in summ else summ
    table = rows.to_html(index=False, classes="t", border=0, na_rep="")
    imgs = "\n".join(f"<h3>{escape(t)}</h3><img src='data:image/png;base64,{b}'>" for t, b in figs)
    html = f"""<!doctype html><html lang="vi"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Khám phá {escape(dataset)}</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1000px;margin:24px auto;padding:0 16px;color:#222;background:#fff}}
img{{max-width:100%}} table.t{{border-collapse:collapse;font-size:13px}} table.t td,table.t th{{padding:3px 8px;border-bottom:1px solid #ddd;text-align:right}}
.box{{background:#f3f6fa;padding:10px 14px;border-radius:8px}}</style></head><body>
<h1>Khám phá {escape(dataset)} với profile {escape(prof.name)}</h1>
<div class="box"><p><b>{n_ok} / {len(summ)}</b> chuỗi đạt (c_peak trong {prof.min_instances}-{prof.max_instances} máy, thiếu ≤ {MAX_MISSING:.0%}, không lỗi).</p>
<p>mu = {prof.capacity:,.0f} {escape(prof.load_unit)} mỗi máy, rho = {prof.rho_target}, nên một máy gánh {prof.capacity * prof.rho_target:,.0f} {escape(prof.load_unit)}.
Bước thời gian {meta['step_s']} giây; dữ liệu từ {escape(meta['t_start'])} đến {escape(meta['t_end'])}.</p></div>
{imgs}
<h2>Bảng từng chuỗi</h2>{table}</body></html>"""
    path = out / "report.html"
    path.write_text(html, encoding="utf-8")
    return path


def run(dataset: str, df: pd.DataFrame, meta: dict, prof: VNFProfile) -> tuple[pd.DataFrame, Path]:
    levels = None
    vr = processed_dir(dataset) / "validate_report.csv"
    if vr.exists():
        v = pd.read_csv(vr)
        levels = dict(zip(v["series_id"].astype(str), v["level"]))
    summ = summarize(df, meta, prof, levels)
    out = results_root() / "explore" / f"{dataset}__{prof.name}"
    out.mkdir(parents=True, exist_ok=True)
    summ.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
    eligible = summ.loc[summ["eligible"], "series_id"].tolist()
    (out / "eligible_series.txt").write_text("\n".join(eligible) + ("\n" if eligible else ""), encoding="utf-8")
    (out / "explore.json").write_text(json.dumps({
        "dataset": dataset, "profile": prof.name, "n_series": int(len(summ)), "n_eligible": len(eligible),
        "validate_used": levels is not None, "unit_match": meta["load_unit"] == prof.load_unit,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    report = write_report(out, dataset, meta, prof, summ, _plots(df, summ, meta, prof))
    return summ, report
