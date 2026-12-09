"""Lệnh compare: bảng tổng hợp, kiểm định Welch (CT16), hình Pareto và kiểm tra thứ tự hợp lý của bước 4.

Cách gộp: mỗi seed lấy trung bình trên mọi (institution, ngày), rồi lấy trung bình và độ lệch chuẩn qua các seed.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = {
    "violation_rate": "vi phạm V̄",
    "drop_rate": "packet loss",
    "inst_hours": "instance-hours/ngày",
    "cost_usd": "USD/ngày",
    "mean_instances": "instance TB",
    "scale_actions": "lần scale/ngày",
    "over_prov": "over-provisioning O",
    "under_prov": "under-provisioning U",
    "p95_ms_median": "p95 trung vị (ms)",
    # giai đoạn A (xem nfvscale/eval/stability.py); tên cột viết bằng lời cho người không chuyên
    "sarate": "SARate: % thời gian đạt SLA (cao tốt)",
    "n_osc": "Số lần dao động/ngày N_osc (thấp tốt)",
    "jitter": "Đổi nhiều hơn nhu cầu, lần/ngày (jitter; 0 tốt, âm = chậm)",
    "tau_under": "% thời gian thiếu instance τ_U (thấp tốt)",
    "tau_over": "% thời gian thừa instance τ_O (thấp tốt)",
    "v_forecast": "vi phạm do cấp thiếu (dự báo thấp)",
    "v_burst": "vi phạm do đỉnh trong bước",
    "v_startup": "vi phạm do instance chưa khởi động xong",
    "v_scalein": "vi phạm ngay sau scale-in",
    "v_cap": "vi phạm khi đã chạm c_max",
}
NEAR_ZERO = 0.01   # "vi phạm gần 0" = dưới 1 % thời gian


def metric_cols(df: pd.DataFrame) -> list[str]:
    """Các chỉ số có trong bảng (kết quả cũ chưa có chỉ số của giai đoạn A vẫn đọc được)."""
    return [m for m in METRICS if m in df.columns]


def per_seed(ep: pd.DataFrame) -> pd.DataFrame:
    return ep.groupby(["policy", "seed"], sort=False)[metric_cols(ep)].mean().reset_index()


def summary(ps: pd.DataFrame, order: list[str]) -> pd.DataFrame:
    g = ps.groupby("policy", sort=False)[metric_cols(ps)]
    m, s = g.mean(), g.std(ddof=1).fillna(0.0)
    if "oracle" in m.index:
        base = ps[ps["policy"] == "oracle"].set_index("seed")["inst_hours"]
        gap = ps.assign(gap=lambda d: d["inst_hours"] / d["seed"].map(base) - 1).groupby("policy")["gap"].mean()
        m["gap_to_oracle"] = gap
    order = [p for p in order if p in m.index] + [p for p in m.index if p not in order]
    return m.loc[order], s.loc[order]


def welch(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """CT16: t = (m1 - m2) / sqrt(s1²/n1 + s2²/n2), p hai phía theo phân phối t (bậc tự do Welch-Satterthwaite).
    Dùng khi mỗi seed là một lần train riêng (PPO ở bước 6). Với baseline, các seed gần như trùng nhau nên
    kiểm định này cho p nhỏ một cách hiển nhiên; khi đó dùng paired() bên dưới."""
    import warnings

    from scipy import stats
    if len(a) < 2 or len(b) < 2:
        return float("nan"), float("nan")
    if np.var(a, ddof=1) + np.var(b, ddof=1) == 0:
        return (0.0, 1.0) if np.mean(a) == np.mean(b) else (float("inf"), 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = stats.ttest_ind(a, b, equal_var=False)
    return float(r.statistic), float(r.pvalue)


def tests(ps: pd.DataFrame, ref: str) -> pd.DataFrame:
    """Welch qua các seed (CT16) cho từng policy so với mốc."""
    rows = []
    a = ps[ps["policy"] == ref]
    for pol in ps["policy"].unique():
        if pol == ref:
            continue
        b = ps[ps["policy"] == pol]
        for col in ["violation_rate", "inst_hours"]:
            t, p = welch(b[col].to_numpy(), a[col].to_numpy())
            rows.append({"so sánh": f"{pol} vs {ref}", "chỉ số": METRICS[col],
                         "chênh": float(b[col].mean() - a[col].mean()), "t": t, "p": p})
    return pd.DataFrame(rows)


def paired(ep: pd.DataFrame, ref: str) -> pd.DataFrame:
    """So từng cặp (institution, ngày): mỗi ngày lấy trung bình qua các seed, rồi so policy với mốc trên CÙNG ngày.

    Đây là cách so công bằng nhất cho baseline vì hai policy gặp đúng cùng tải. Báo:
      chênh      trung bình (policy - mốc) trên mọi ngày
      tốt hơn    % số ngày policy tốt hơn mốc (vi phạm thấp hơn, hoặc rẻ hơn)
      p          kiểm định t ghép cặp (paired t-test) trên các ngày; p < 0,05 là khác thật
    """
    import warnings

    from scipy import stats
    day = ep.groupby(["policy", "series_id", "day"], sort=False)[["violation_rate", "inst_hours"]].mean()
    if ref not in day.index.get_level_values(0):
        return pd.DataFrame()
    base = day.loc[ref]
    rows = []
    for pol in dict.fromkeys(day.index.get_level_values(0)):
        if pol == ref:
            continue
        cur = day.loc[pol].reindex(base.index)
        for col in ["violation_rate", "inst_hours"]:
            d = (cur[col] - base[col]).dropna().to_numpy()
            if len(d) > 1 and d.std() > 0:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    p = float(stats.ttest_1samp(d, 0.0).pvalue)
            else:
                p = 1.0 if not d.any() else 0.0
            rows.append({"so sánh": f"{pol} vs {ref}", "chỉ số": METRICS[col], "chênh": float(d.mean()),
                         "tốt hơn": float((d < 0).mean()), "kém hơn": float((d > 0).mean()),
                         "n_ngày": len(d), "p": p})
    return pd.DataFrame(rows)


def sanity(m: pd.DataFrame) -> list[dict]:
    """Điều kiện đạt của bước 4 (sửa 01/11/2026):
      oracle vi phạm dưới 1 % và không policy nào "trội hơn" nó (vừa rẻ hơn vừa ít vi phạm hơn);
      policy nào rẻ hơn oracle thì phải vi phạm nhiều hơn hẳn (under-provisioning, là đánh đổi chứ không phải lỗi);
      static vi phạm dưới 1 % và đắt nhất;
      hpa, threshold rẻ hơn static nhưng vi phạm nhiều hơn oracle.
    """
    out = []
    base = {p.split(":")[0]: p for p in m.index}

    def add(text, ok):
        out.append({"check": text, "ok": bool(ok)})

    V, C = m["violation_rate"], m["inst_hours"]
    if "oracle" in base:
        o = base["oracle"]
        add(f"oracle vi phạm gần 0 (V̄ = {V[o]:.2%} < 1 %)", V[o] < NEAR_ZERO)
        dom = [p for p in m.index if p != o and V[p] <= V[o] and C[p] <= C[o]]
        add("không policy nào vừa rẻ hơn vừa ít vi phạm hơn oracle"
            + (f" (bị vượt bởi: {', '.join(dom)})" if dom else ""), not dom)
        for p in m.index:
            if p != o and C[p] < C[o]:
                add(f"{p} rẻ hơn oracle {1 - C[p] / C[o]:.0%} nhưng vi phạm gấp "
                    f"{V[p] / max(V[o], 1e-9):.0f} lần (under-provisioning: đánh đổi hợp lý)", V[p] > 2 * V[o])
    if "static" in base:
        s = base["static"]
        add(f"static vi phạm gần 0 (V̄ = {V[s]:.2%} < 1 %)", V[s] < NEAR_ZERO)
        add("static đắt nhất", C[s] >= C.max() - 1e-9)
    for p in sorted(m.index):
        if p.split(":")[0] in ("hpa", "threshold"):
            if "static" in base:
                add(f"{p} rẻ hơn static", C[p] < C[base["static"]])
            if "oracle" in base:
                add(f"{p} vi phạm nhiều hơn oracle (chỉ phản ứng sau khi tải đã lên)", V[p] > V[base["oracle"]])
    return out


def pareto_png(m: pd.DataFrame, s: pd.DataFrame, path: Path, title: str) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=130)
    for p in m.index:
        ax.errorbar(m.loc[p, "inst_hours"], 100 * m.loc[p, "violation_rate"], xerr=s.loc[p, "inst_hours"],
                    yerr=100 * s.loc[p, "violation_rate"], fmt="o", capsize=3)
        ax.annotate(p, (m.loc[p, "inst_hours"], 100 * m.loc[p, "violation_rate"]), textcoords="offset points",
                    xytext=(6, 4), fontsize=9)
    ax.set_xlabel("chi phí (instance-hours mỗi ngày, trung bình mỗi institution)")
    ax.set_ylabel("vi phạm SLA (% thời gian)")
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def compare(run_dir: Path, ref: str | None = None) -> dict:
    run_dir = Path(run_dir)
    ep = pd.read_csv(run_dir / "episodes.csv")
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    ps = per_seed(ep)
    m, s = summary(ps, meta["policies"])
    if ref is None:
        ref = next((p for p in m.index if p.startswith("hpa")), m.index[0])
    tt = tests(ps, ref)
    pt = paired(ep, ref)
    checks = sanity(m)
    m.to_csv(run_dir / "summary_mean.csv")
    s.to_csv(run_dir / "summary_sd.csv")
    tt.to_csv(run_dir / "welch.csv", index=False)
    pt.to_csv(run_dir / "paired.csv", index=False)
    png = pareto_png(m, s, run_dir / "pareto.png", f"{meta['scenario']} / {meta['split']}, {len(meta['seeds'])} seed")
    return {"mean": m, "sd": s, "tests": tt, "paired": pt, "seed_sd_max": float(s["violation_rate"].max()), "checks": checks, "ref": ref, "meta": meta, "pareto": png,
            "n_episodes": int(len(ep) / max(1, len(meta["policies"]) * len(meta["seeds"])))}
