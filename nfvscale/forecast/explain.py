"""Lệnh forecast-explain: TFT dựa vào biến nào, và nhìn lại bao xa.

TFT có sẵn hai thứ để đọc (Lim et al. 2021):
  - Weight chọn biến (variable selection): ở mỗi bước, TFT chia 100 % "sự chú ý" cho các biến đầu vào.
    Ví dụ ly 0,6 và holiday 0,1 nghĩa là trung bình 60 % weight dành cho tải quá khứ, 10 % cho cờ ngày lễ.
    Tính riêng cho static feature (static), phần nhìn lại 144 bước (encoder) và phần H bước tương lai (decoder).
  - Attention theo lag: khi dự báo, TFT nhìn lại bước quá khứ nào nhiều nhất. Đỉnh ở lag 144 nghĩa là
    nó nhìn "cùng giờ hôm qua"; đỉnh ở lag 1 nghĩa là nhìn "bước vừa rồi".
Ghi ra results/forecast/<scenario>/<model>/explain.json, explain_variables.csv, explain.png
(model = tft_q, hoặc tft_q_nocal là TFT không có calendar feature).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from nfvscale.forecast.features import KNOWN
from nfvscale.forecast.runtime import forecast_dir
from nfvscale.scenario import Scenario

CAL_MIN = 0.01  # điều kiện đạt: calendar feature chiếm ít nhất 1 % weight ở encoder hoặc decoder
BLUE, ORANGE, INK, MUTED = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"


def explain(scn: Scenario, n_windows: int = 4000, model: str = "tft_q") -> dict:
    from nfvscale.forecast.models.tft import explain_tft
    from nfvscale.forecast.neural_common import known_reals
    r = explain_tft(scn, n_windows, model)
    out = forecast_dir(scn) / model
    out.mkdir(parents=True, exist_ok=True)
    rows = [{"part": part, "variable": k, "weight": float(v), "calendar": k in KNOWN}
            for part in ("static", "encoder", "decoder") for k, v in r[part].items()]
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "explain_variables.csv", index=False)
    att = r["attention"]
    lags = np.arange(len(att), 0, -1)  # phần tử cuối của encoder là bước ngay trước origin (latency 1)
    cal = {p: float(tab[(tab.part == p) & tab.calendar]["weight"].sum()) for p in ("encoder", "decoder")}
    top_lag = int(lags[int(np.argmax(att))])
    rep = {"n_windows": r["n_windows"], "static": r["static"], "encoder": r["encoder"], "decoder": r["decoder"],
           "calendar_weight": cal, "attention_top_lag": top_lag,
           "attention_by_lag": {int(l): float(a) for l, a in zip(lags, att)}}
    (out / "explain.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    rep["png"] = str(_plot(tab, lags, att, out / "explain.png"))
    rep["dir"] = str(out)
    rep["passed"] = max(cal.values()) >= CAL_MIN if known_reals(model) else None  # bản _nocal: không có gì để kiểm
    return rep


def _plot(tab: pd.DataFrame, lags, att, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(1, 4, figsize=(17, 4.6), gridspec_kw={"width_ratios": [1, 1.2, 1.2, 1.8]})
    titles = {"static": "Static feature", "encoder": "Nhìn lại 144 bước", "decoder": "H bước tới (biết trước)"}
    for ax, part in zip(axes[:3], ("static", "encoder", "decoder")):
        t = tab[tab.part == part].sort_values("weight")
        ax.barh(t["variable"], t["weight"], color=[ORANGE if c else BLUE for c in t["calendar"]], height=0.6)
        for y, v in enumerate(t["weight"]):
            ax.text(v + 0.01, y, f"{v:.0%}", va="center", fontsize=8, color=MUTED)
        ax.set_title(titles[part], fontsize=10, color=INK, loc="left")
        ax.set_xlim(0, max(1e-3, t["weight"].max()) * 1.3)
        ax.tick_params(labelsize=8, colors=MUTED)
        ax.xaxis.set_visible(False)
        for s in ("top", "right", "bottom"):
            ax.spines[s].set_visible(False)
    axes[0].legend(handles=[Patch(color=ORANGE, label="calendar feature"), Patch(color=BLUE, label="biến khác")],
                   fontsize=8, frameon=False, loc="lower right")
    ax = axes[3]
    ax.plot(lags, att, color=BLUE, lw=2)
    ax.set_xlim(lags.max(), 1)
    ax.set_xlabel("Latency (số bước 10 phút trước thời điểm dự báo)", fontsize=8, color=MUTED)
    ax.set_title("Attention: TFT nhìn lại bước nào", fontsize=10, color=INK, loc="left", pad=16)
    for x, lab in ((144, "hôm qua"), (72, "12 giờ trước"), (6, "1 giờ trước")):
        if x <= lags.max():
            ax.axvline(x, color="#d9d8d2", lw=1, zorder=0)
            ax.text(x, ax.get_ylim()[1], lab, fontsize=7, color=MUTED, ha="right" if x == lags.max() else "center",
                    va="bottom")
    ax.tick_params(labelsize=8, colors=MUTED)
    ax.grid(axis="y", color="#ecebe6", lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
