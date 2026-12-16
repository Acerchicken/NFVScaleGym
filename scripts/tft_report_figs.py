"""Vẽ các hình cho báo cáo phần train TFT (không train lại gì, chỉ đọc file đã có).

Chạy từ thư mục repo:
    python scripts/tft_report_figs.py
    python scripts/tft_report_figs.py --split test      # nếu đã có pred_test.parquet

Đọc:
    runs/forecast/<scn>/tft_q/log/version_*/metrics.csv   (log loss theo epoch, do CSVLogger ghi khi train)
    runs/forecast/<scn>/tft_q/train_info.json
    results/forecast/<scn>/<model>/pred_<split>.parquet   (cache dự báo của forecast-bench)
    results/forecast/<scn>/bench_<split>.csv              (bảng điểm của forecast-bench)
    Data/processed/cesnet_ts24/series.parquet             (tải thật)
Ghi vào results/forecast/<scn>/report_tft/:
    fig1_loss_curve.png, fig2_models.png, fig3_horizon.png, fig4_forecast_vs_actual.png,
    fig5_cov90_per_institution.png, horizon_table.csv, per_institution.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nfvscale.forecast.runtime import cache_path, forecast_dir  # noqa: E402
from nfvscale.paths import runs_root  # noqa: E402
from nfvscale.scenario import load_scenario, read_series  # noqa: E402

C = {"tft_q": "#2a6fdb", "lstm_q": "#e07b39", "naive": "#7f7f7f", "holt_winters": "#59a14f",
     "season_day": "#b07aa1", "season_week": "#9c755f", "tft_q_nocal": "#76b7b2", "timesfm": "#e15759"}
NAME = {"tft_q": "TFT", "lstm_q": "LSTM", "naive": "naive", "holt_winters": "Holt-Winters",
        "season_day": "season_day", "season_week": "season_week", "tft_q_nocal": "TFT không calendar",
        "timesfm": "TimesFM"}


def latest_log(model_dir: Path) -> Path:
    """Lấy metrics.csv của lần train dài nhất (các version ngắn là lần chạy thử bị dừng)."""
    logs = sorted(model_dir.glob("log/version_*/metrics.csv"), key=lambda p: p.stat().st_size)
    if not logs:
        raise FileNotFoundError(f"Không thấy log/version_*/metrics.csv trong {model_dir}")
    return logs[-1]


def fig_loss(scn, out: Path, model: str = "tft_q") -> dict:
    d = runs_root() / "forecast" / scn.name / model
    m = pd.read_csv(latest_log(d))
    tr = m.dropna(subset=["train_loss_epoch"]).groupby("epoch")["train_loss_epoch"].last()
    va = m.dropna(subset=["val_loss"]).groupby("epoch")["val_loss"].last()
    best = int(va.idxmin())
    info = json.loads((d / "train_info.json").read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(tr.index + 1, tr.values, "-o", ms=3, color="#7f7f7f", label="train loss")
    ax.plot(va.index + 1, va.values, "-o", ms=3, color=C["tft_q"], label="validation loss")
    ax.axvline(best + 1, ls="--", color="#59a14f")
    ax.annotate(f"best epoch {best + 1}\nval loss {va.min():.4f}", (best + 1, va.min()),
                xytext=(10, 25), textcoords="offset points", fontsize=9, color="#2d6a2d")
    ax.set_xlabel("epoch (mỗi epoch = 300 batch x 128 window)")
    ax.set_ylabel("quantile loss (pinball, thang log)")
    ax.set_title(f"{NAME.get(model, model)}: loss theo epoch "
                 f"({len(va)} epoch, dừng sớm sau 4 epoch không cải thiện; {info['train_seconds'] / 60:.0f} phút)")
    ax.title.set_fontsize(10)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fig1_loss_curve.png", dpi=150)
    plt.close(fig)
    return {"epochs": len(va), "best_epoch": best + 1, "best_val_loss": float(va.min()),
            "train_loss_at_best": float(tr.get(best, np.nan)), "first_val_loss": float(va.iloc[0]),
            "minutes": info["train_seconds"] / 60}


def fig_models(scn, split: str, out: Path):
    p = forecast_dir(scn) / f"bench_{split}.csv"
    if not p.exists():
        print(f"  bỏ qua fig2: chưa có {p}")
        return
    b = pd.read_csv(p)
    b = b[b["series"] == "all"].set_index("model")
    order = [m for m in ["season_week", "season_day", "naive", "holt_winters", "lstm_q", "tft_q_nocal",
                         "timesfm", "tft_q"] if m in b.index]
    b = b.loc[order]
    fig, axs = plt.subplots(1, 3, figsize=(12, 4))
    for ax, col, title in zip(axs, ["MAE", "pinball90", "cov90"],
                              ["MAE của P50 (instance), thấp = tốt", "pinball loss của P90, thấp = tốt",
                               "cov90: tải thật ≤ P90 (mục tiêu 90 %)"]):
        v = b[col] * (100 if col == "cov90" else 1)
        ax.barh([NAME.get(m, m) for m in order], v, color=[C.get(m, "#999") for m in order])
        for i, x in enumerate(v):
            ax.text(x, i, f" {x:.1f}%" if col == "cov90" else f" {x:.3f}", va="center", fontsize=8)
        if col == "cov90":
            ax.axvspan(85, 95, color="#59a14f", alpha=0.12)
            ax.axvline(90, color="#59a14f", ls="--")
            ax.set_xlim(80, 102)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle(f"So sánh forecaster trên {split} set (26 institution)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "fig2_models.png", dpi=150)
    plt.close(fig)


def errors(scn, split: str, models: list[str], actual: pd.DataFrame, mu_rho: float) -> pd.DataFrame:
    rows = []
    for m in models:
        p = cache_path(scn, m, split)
        if not p.exists():
            print(f"  bỏ qua {m}: chưa có {p}")
            continue
        d = pd.read_parquet(p)
        d["series_id"] = d["series_id"].astype(str)
        d["t_target"] = d["t"] + pd.to_timedelta((d["h"] - 1) * scn.step_s, unit="s")
        d = d.merge(actual, on=["series_id", "t_target"], how="inner")
        e = (d["load"] - d["p90"]) / mu_rho
        rows.append(pd.DataFrame({
            "model": m, "series_id": d["series_id"], "h": d["h"], "t": d["t"], "t_target": d["t_target"],
            "ae": (d["p50"] - d["load"]).abs() / mu_rho, "pin90": np.maximum(0.9 * e, -0.1 * e),
            "in90": (d["load"] <= d["p90"]).astype(float), "below10": (d["load"] < d["p10"]).astype(float),
            "load": d["load"] / mu_rho, "p10": d["p10"] / mu_rho, "p50": d["p50"] / mu_rho, "p90": d["p90"] / mu_rho,
        }))
    return pd.concat(rows, ignore_index=True)


def fig_horizon(err: pd.DataFrame, out: Path):
    t = err.groupby(["model", "h"]).agg(MAE=("ae", "mean"), cov90=("in90", "mean")).reset_index()
    t.to_csv(out / "horizon_table.csv", index=False)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for m, g in t.groupby("model"):
        axs[0].plot(g["h"] * 10, g["MAE"], "-o", color=C.get(m), label=NAME.get(m, m))
        axs[1].plot(g["h"] * 10, g["cov90"] * 100, "-o", color=C.get(m), label=NAME.get(m, m))
    axs[0].set_title("MAE (instance) theo khoảng đoán trước", fontsize=10)
    axs[1].set_title("cov90 theo khoảng đoán trước (mục tiêu 90 %)", fontsize=10)
    axs[1].axhspan(85, 95, color="#59a14f", alpha=0.12)
    axs[1].axhline(90, color="#59a14f", ls="--")
    for ax in axs:
        ax.set_xlabel("đoán trước bao nhiêu phút")
        ax.set_xticks([10, 20, 30, 40, 50, 60])
        ax.grid(alpha=0.3)
    axs[0].legend()
    fig.tight_layout()
    fig.savefig(out / "fig3_horizon.png", dpi=150)
    plt.close(fig)


def fig_examples(scn, err: pd.DataFrame, out: Path, days: int = 4, h_show: int = 6):
    e = err[(err["model"] == "tft_q") & (err["h"] == h_show)]
    peak = e.groupby("series_id")["load"].quantile(0.99)
    seen = [s for s in scn.train_series if s in peak.index]
    unseen = [s for s in scn.unseen_series if s in peak.index]
    picks = []
    if seen:
        picks.append((peak[seen].idxmax(), "institution lớn, có trong train"))
    if unseen:
        picks.append((peak[unseen].idxmax(), "institution unseen, chưa thấy khi train"))
    fig, axs = plt.subplots(len(picks), 1, figsize=(12, 3.4 * len(picks)), squeeze=False)
    for ax, (sid, label) in zip(axs[:, 0], picks):
        g = e[e["series_id"] == sid].sort_values("t_target")
        t0 = g["t_target"].min().normalize() + pd.Timedelta(days=1)
        g = g[(g["t_target"] >= t0) & (g["t_target"] < t0 + pd.Timedelta(days=days))]
        x = g["t_target"].dt.tz_convert("Europe/Prague")
        ax.fill_between(x, g["p10"], g["p90"], color=C["tft_q"], alpha=0.2, label="khoảng P10–P90 của TFT")
        ax.plot(x, g["p50"], color=C["tft_q"], lw=1, label="P50 của TFT")
        ax.plot(x, g["load"], color="black", lw=0.8, label="tải thật")
        over = g["load"] > g["p90"]
        ax.scatter(x[over], g.loc[over, "load"], s=8, color="#d62728", zorder=3, label="tải thật vượt P90")
        cov = 1 - over.mean()
        ax.set_title(f"{sid} ({label}): đoán trước {h_show * 10} phút, {days} ngày của val set; "
                     f"tải ≤ P90 ở {cov:.0%} số bước", fontsize=10)
        ax.set_ylabel("tải (đơn vị instance)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper right", ncol=4)
    fig.tight_layout()
    fig.savefig(out / "fig4_forecast_vs_actual.png", dpi=150)
    plt.close(fig)


def fig_per_inst(scn, err: pd.DataFrame, out: Path):
    e = err[err["model"] == "tft_q"]
    t = e.groupby("series_id").agg(MAE=("ae", "mean"), cov90=("in90", "mean"), peak=("load", lambda s: s.quantile(.99)))
    t["group"] = np.where(t.index.isin(scn.unseen_series), "unseen", "train")
    t = t.sort_values("peak")
    t.to_csv(out / "per_institution.csv")
    fig, ax = plt.subplots(figsize=(12, 3.8))
    col = [("#e15759" if g == "unseen" else C["tft_q"]) for g in t["group"]]
    ax.bar(range(len(t)), t["cov90"] * 100, color=col)
    ax.axhspan(85, 95, color="#59a14f", alpha=0.12)
    ax.axhline(90, color="#59a14f", ls="--")
    ax.set_xticks(range(len(t)))
    ax.set_xticklabels([s.replace("inst_", "") for s in t.index], rotation=90, fontsize=8)
    ax.set_ylim(60, 100)
    ax.set_ylabel("cov90 (%)")
    ax.set_xlabel("institution, xếp từ nhỏ tới lớn (đỏ = unseen)")
    ok = ((t["cov90"] >= .85) & (t["cov90"] <= .95)).sum()
    ax.set_title(f"TFT: P90 có đúng 90 % ở từng institution không? {ok}/{len(t)} institution nằm trong 85–95 %",
                 fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig5_cov90_per_institution.png", dpi=150)
    plt.close(fig)
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default="A_fw_cesnet")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--models", nargs="+", default=["tft_q", "lstm_q", "naive"])
    a = ap.parse_args()
    scn = load_scenario(a.scenario)
    out = forecast_dir(scn) / "report_tft"
    out.mkdir(parents=True, exist_ok=True)
    mu_rho = scn.profile.capacity * scn.profile.rho_sla
    print(f"Ghi hình vào {out}")
    s = fig_loss(scn, out)
    print(f"  fig1 loss: {s}")
    fig_models(scn, a.split, out)
    ids = scn.train_series + scn.unseen_series
    act = read_series(scn.dataset, ids).rename(columns={"t": "t_target"})
    lo, hi = scn.split[a.split]
    act = act[(act["t_target"] >= lo) & (act["t_target"] < hi)]
    err = errors(scn, a.split, a.models, act, mu_rho)
    fig_horizon(err, out)
    fig_examples(scn, err, out)
    t = fig_per_inst(scn, err, out)
    print(pd.read_csv(out / "horizon_table.csv").pivot(index="h", columns="model").round(3).to_string())
    print(t.round(3).to_string())
    print("Xong.")


if __name__ == "__main__":
    main()
