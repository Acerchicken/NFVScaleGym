"""Lệnh report: gom kết quả các thí nghiệm đã chạy (run-exp) thành bảng CSV, Markdown và hình PNG cho luận văn.

Đọc results/experiments/<tên>/ (manifest.json cho biết kiểu báo cáo), ghi reports/thesis/:
  <tên>.md, <tên>*.csv, <tên>*.png   một bộ cho mỗi thí nghiệm
  README.md                            mục lục: thí nghiệm nào, chạy từ commit nào, file cấu hình nào
Kiểu báo cáo (khóa report trong file YAML):
  forecast        TN1  bảng MAE, pinball, cov90 của các forecaster; calendar feature giúp bao nhiêu
  main            TN2  bảng chính mọi policy (trung bình ± độ lệch qua seed), so từng ngày, Welch, hình Pareto
  sweep           TN3  V và chi phí theo một tham số (startup time); lợi ích của dự báo so với hpa
  pareto          TN4  đường Pareto chi phí - vi phạm của từng họ policy khi đổi tham số
  generalization  TN5  institution chưa thấy (unseen) so với institution dùng để train
  sensitivity     TN6  mỗi policy thay đổi ra sao khi μ, intra-step fluctuation, SLA khác giả định
"""
from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from nfvscale.exp.runner import experiments_root
from nfvscale.paths import REPO_ROOT

PALETTE = ["#2a78d6", "#eb6834", "#1f9e74", "#8a5cd1", "#c9a227", "#d6457a", "#4f5b66", "#5bb5e0"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#ecebe6"


@dataclass
class Section:
    lines: list[str] = field(default_factory=list)
    files: list[Path] = field(default_factory=list)

    def add(self, *lines: str) -> None:
        self.lines += list(lines)


# ---------------------------------------------------------------------------- tiện ích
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


def family(policy: str) -> str:
    """Họ policy để nối các mức tham số trên hình Pareto: hpa:0.7 -> hpa, fcast:tft_q:p70 -> fcast:tft_q,
    ppo:fcast:tft_q@wv20 -> ppo:fcast:tft_q, ppo:fcast:tft_q@margin_wv5 -> ppo:fcast:tft_q@margin
    (nhãn wv<số> ở cuối là mức w_v; phần nhãn còn lại là một biến thể riêng, vẽ thành đường riêng)."""
    import re

    from nfvscale.rl.spec import is_rl
    if is_rl(policy):
        base, _, tag = policy.partition("@")
        variant = re.sub(r"(^|_)wv[\d.]+$", "", tag)
        return f"{base}@{variant}" if variant else base
    if policy.startswith("fcast:"):
        return ":".join(policy.split(":")[:2])
    return policy.split(":")[0]


def _fig(n: int = 1, w: float = 6.4, h: float = 4.2):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, n, figsize=(w * n, h), dpi=130, squeeze=False)
    for ax in axes[0]:
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=8, colors=MUTED)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    return fig, list(axes[0])


def _save(fig, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return path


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


# ---------------------------------------------------------------------------- từng kiểu báo cáo
def report_forecast(exp_dir: Path, out: Path, name: str) -> Section:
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
    from nfvscale.forecast.bench import checks
    sec.add(*[f"- {msg}" for _, msg in checks(res)], "")

    t = res[res["series"] == "all"].sort_values("MAE")
    fig, (a1, a2) = _fig(2, 5.2, 3.8)
    y = np.arange(len(t))
    a1.barh(y, t["MAE"], color=PALETTE[0], height=0.6)
    a2.barh(y, t["pinball90"], color=PALETTE[1], height=0.6)
    for ax, title in ((a1, "MAE (instance)"), (a2, "pinball90 (instance)")):
        ax.set_yticks(y, t["model"])
        ax.invert_yaxis()
        ax.set_title(title, fontsize=10, color=INK, loc="left")
    sec.files.append(_save(fig, out / f"{name}.png"))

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


def report_main(exp_dir: Path, out: Path, name: str) -> Section:
    sec = Section()
    d = step_dir(exp_dir, "evaluate")
    run = dict(variant_runs(d)).get("base") or variant_runs(d)[0][1]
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


def _variant_frame(d: Path) -> pd.DataFrame:
    rows = []
    for label, run in variant_runs(d):
        m, _ = load_summary(run)
        for p in m.index:
            rows.append({"variant": label, "policy": p, **m.loc[p].to_dict()})
    return pd.DataFrame(rows)


def report_sweep(exp_dir: Path, out: Path, name: str) -> Section:
    sec = Section()
    df = _variant_frame(step_dir(exp_dir, "evaluate"))
    m = df["variant"].str.extract(r"^(\w+)=([-\d.e]+)$")
    key = m[0].dropna().iloc[0]
    df["x"] = m[1].astype(float)
    if key == "startup_s":
        df["x"] = df["x"] / 60.0
    xlabel = "startup time trung vị (phút)" if key == "startup_s" else key
    df = df.sort_values(["policy", "x"])
    df.to_csv(out / f"{name}.csv", index=False)
    fig, (a1, a2) = _fig(2, 5.4, 3.9)
    for i, (p, g) in enumerate(df.groupby("policy", sort=False)):
        c = PALETTE[i % len(PALETTE)]
        a1.plot(g["x"], 100 * g["violation_rate"], "o-", color=c, label=p, lw=1.8, ms=4)
        a2.plot(g["x"], g["inst_hours"], "o-", color=c, label=p, lw=1.8, ms=4)
    a1.set_ylabel("vi phạm SLA (% thời gian)", fontsize=9, color=MUTED)
    a2.set_ylabel("instance-hours mỗi ngày", fontsize=9, color=MUTED)
    for ax in (a1, a2):
        ax.set_xlabel(xlabel, fontsize=9, color=MUTED)
    a1.legend(fontsize=7, frameon=False)
    sec.files.append(_save(fig, out / f"{name}.png"))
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


def report_pareto(exp_dir: Path, out: Path, name: str) -> Section:
    sec = Section()
    d = step_dir(exp_dir, "evaluate")
    run = dict(variant_runs(d)).get("base") or variant_runs(d)[0][1]
    m, s = load_summary(run)
    df = m[["violation_rate", "inst_hours"]].assign(family=[family(p) for p in m.index]).reset_index(names="policy")
    df.to_csv(out / f"{name}.csv", index=False)
    fig, (ax,) = _fig(1, 7.2, 4.8)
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
    sec.files.append(_save(fig, out / f"{name}.png"))
    sec.add("Mỗi điểm là một mức tham số, nối các mức của cùng một họ policy. Đường nằm thấp hơn và lệch trái hơn "
            "là tốt hơn (cùng chi phí mà ít vi phạm hơn).", "", md_table(policy_table(m, s)), "")
    return sec


def report_generalization(exp_dir: Path, out: Path, name: str) -> Section:
    sec = Section()
    runs = {}
    for sid in ("train", "unseen"):
        d = step_dir(exp_dir, "evaluate", sid)
        runs[sid] = load_summary(dict(variant_runs(d)).get("base") or variant_runs(d)[0][1])[0]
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


def report_sensitivity(exp_dir: Path, out: Path, name: str) -> Section:
    sec = Section()
    df = _variant_frame(step_dir(exp_dir, "evaluate"))
    df.to_csv(out / f"{name}.csv", index=False)
    labels = list(dict.fromkeys(df["variant"]))
    pols = list(dict.fromkeys(df["policy"]))
    V = df.pivot(index="policy", columns="variant", values="violation_rate").loc[pols, labels]
    show = V.map(lambda v: pct(v)).reset_index()
    sec.add("**Vi phạm V̄ theo từng giả định**", "", md_table(show), "")
    if "gap_to_oracle" in df:
        G = df.pivot(index="policy", columns="variant", values="gap_to_oracle").loc[pols, labels]
        sec.add("**Đắt hơn oracle (cùng giả định)**", "", md_table(G.map(lambda v: f"{100 * v:+.0f} %").reset_index()), "")
    fig, (ax,) = _fig(1, max(6.4, 1.1 * len(labels) + 2), 4.2)
    w = 0.8 / max(1, len(pols))
    x = np.arange(len(labels))
    for i, p in enumerate(pols):
        ax.bar(x + i * w - 0.4 + w / 2, 100 * V.loc[p].to_numpy(), w, color=PALETTE[i % len(PALETTE)], label=p)
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("vi phạm SLA (% thời gian)", fontsize=9, color=MUTED)
    ax.legend(fontsize=7, frameon=False)
    sec.files.append(_save(fig, out / f"{name}.png"))
    return sec


REPORTERS = {"forecast": report_forecast, "main": report_main, "sweep": report_sweep, "pareto": report_pareto,
             "generalization": report_generalization, "sensitivity": report_sensitivity}


# ---------------------------------------------------------------------------- cả báo cáo
def report(out_dir: Path | None = None, quick: bool = False, names: list[str] | None = None, log=print) -> Path:
    root = experiments_root(quick)
    out = Path(out_dir) if out_dir else REPO_ROOT / "reports" / ("thesis_quick" if quick else "thesis")
    out.mkdir(parents=True, exist_ok=True)
    exps = sorted(p.parent for p in root.glob("*/manifest.json"))
    if names:
        exps = [e for e in exps if e.name in names]
    if not exps:
        raise FileNotFoundError(f"Chưa có thí nghiệm nào đã chạy trong {root}. Chạy trước: python -m nfvscale run-exp ...")
    index = ["# Kết quả thí nghiệm", "", "| thí nghiệm | báo cáo | commit | file cấu hình | chạy lúc |", "|---|---|---|---|---|"]
    for e in exps:
        man = json.loads((e / "manifest.json").read_text(encoding="utf-8"))
        kind = man.get("report")
        if kind not in REPORTERS:
            log(f"  {e.name}: kiểu báo cáo '{kind}' không có, bỏ qua")
            continue
        try:
            sec = REPORTERS[kind](e, out, e.name)
        except FileNotFoundError as err:
            log(f"  {e.name}: chưa đủ kết quả ({err}), bỏ qua")
            continue
        git = man["git"]
        commit = git["commit"][:10] + (" (có sửa chưa commit)" if git.get("dirty") else "")
        head = [f"# {man['title']}", "",
                f"Scenario {man['scenario']}. Commit {commit}. Cấu hình {man['config_file']} "
                f"(bản chép: {e / 'config.yaml'}). Chạy lúc {man['time']}" + (", bản thử --quick." if man["quick"] else "."),
                ""]
        imgs = [f"![{f.stem}]({f.name})" for f in sec.files if f.parent == out]
        (out / f"{e.name}.md").write_text("\n".join(head + sec.lines + imgs) + "\n", encoding="utf-8")
        index.append(f"| {man['title']} | [{e.name}.md]({e.name}.md) | {commit} | {man['config_file']} | {man['time']} |")
        log(f"  {e.name}: {out / (e.name + '.md')}")
    (out / "README.md").write_text("\n".join(index) + "\n", encoding="utf-8")
    return out

