"""Lệnh forecast-bench: dự báo trên một tập (train/val/test), lưu cache dự báo, rồi chấm điểm.

Với mỗi model và mỗi institution của scenario (cả nhóm train lẫn unseen), dự báo tại mọi bước của tập:
origin t là bước đầu tiên được dự báo, h = 1..H là bước t + h - 1, chỉ dùng dữ liệu tới bước t - 1
(đúng như lúc bộ co giãn phải quyết định ở đầu bước t).

Ghi ra results/forecast/<scenario>/:
  <model>/pred_<tập>.parquet   cache dự báo, đơn vị tải thật (pps): series_id, t, h, p10, p50, p90.
                                 Policy fcast:<model> và môi trường Gym đọc lại cache này.
  bench_<tập>.csv                bảng điểm, mỗi dòng một (model, nhóm institution)

Các điểm, tính theo đơn vị instance: sai số tải chia cho mu x rho_SLA (năng lực dùng được của một instance,
3.250 x 0,845 = 2.746 pps với fw_cnf_quarter). Ví dụ đoán 10.000 pps mà thật là 12.746 pps thì sai 1,0 instance.
Dùng đơn vị instance vì đó là thứ bộ co giãn quyết định, và để một institution rất nhỏ không lấn át cả bảng.
  MAE        trung bình |P50 - tải thật|, càng nhỏ càng tốt. MAE_h1, MAE_hH: chỉ horizon 1 bước và horizon H bước.
  MAE_rel    sai số tương đối: |P50 - tải| / trung vị tải train của institution, lấy trung vị qua các institution
             (0,40 = institution điển hình sai 40 % tải điển hình của nó).
  pinball90  loss function pinball ở q = 0,9 (CT12), chấm P90 (đoán thấp bị phạt gấp 9 lần đoán cao).
  cov90      tỉ lệ số lần tải thật <= P90. Mong muốn khoảng 90 % (đạt nếu 85-95 %).
  cov10      tỉ lệ số lần tải thật < P10. Mong muốn khoảng 10 %.
  width      trung bình (P90 - P10): khoảng càng hẹp mà vẫn phủ đúng thì càng tốt.
Các ô thiếu đã phải điền (filled) không được chấm.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from nfvscale.forecast.features import build_frame
from nfvscale.forecast.simple import SIMPLE, predict_simple
from nfvscale.paths import results_root
from nfvscale.scenario import Scenario

ALL_MODELS = SIMPLE + ("lstm_q", "tft_q", "tft_q_nocal", "timesfm")


def forecast_dir(scn: Scenario) -> Path:
    return results_root() / "forecast" / scn.name


def cache_path(scn: Scenario, model: str, split: str) -> Path:
    return forecast_dir(scn) / model / f"pred_{split}.parquet"


def _ids(scn: Scenario, which: str) -> list[str]:
    return list({"train": scn.train_series, "unseen": scn.unseen_series, "all": scn.all_series}[which])


def split_origins(df: pd.DataFrame, scn: Scenario, split: str, every: int = 1) -> pd.DatetimeIndex:
    """Các origin dự báo của một tập: mọi bước, hoặc cứ every bước lấy một (every = 6: mỗi giờ một origin)."""
    a, b = scn.split[split]
    times = pd.DatetimeIndex(df.drop_duplicates("time_idx").sort_values("time_idx")["t"])
    return times[(times >= a) & (times < b)][::max(1, int(every))]


def predict_split(scn: Scenario, model: str, split: str, H: int = 6, frame: tuple | None = None,
                  every: int = 1, context: int | None = None, log=print) -> pd.DataFrame:
    """Dự báo cho mọi institution của scenario tại mọi bước của tập, đổi ra đơn vị tải và ghi cache.
    every > 1 chỉ áp dụng cho timesfm (chậm): dự báo cứ every bước một origin; các bước khác policy fcast:timesfm
    sẽ dùng tải hôm qua thay thế."""
    from nfvscale.forecast.neural import NEURAL, model_scales, predict_neural
    ids = _ids(scn, "all")
    a, b = scn.split[split]
    t0 = time.time()
    if model in SIMPLE:
        df, scales = frame if frame is not None else build_frame(scn, ids)
        times = pd.DatetimeIndex(df.drop_duplicates("time_idx").sort_values("time_idx")["t"])
        p = predict_simple(model, df, times[(times >= a) & (times < b)], H, scn.split["train"][1])
    elif model in NEURAL:
        df, scales = build_frame(scn, ids, model_scales(scn, model))
        p = predict_neural(scn, model, ids, a, b, df=df, log=log)
    elif model == "timesfm":
        from nfvscale.forecast.foundation import CONTEXT_DEFAULT, predict_timesfm
        df, scales = frame if frame is not None else build_frame(scn, ids)
        org = split_origins(df, scn, split, every)
        log(f"  timesfm: {len(org):,} origin x {len(ids)} institution, nhìn lại {context or CONTEXT_DEFAULT} bước...")
        p = predict_timesfm(df, org, H, context or CONTEXT_DEFAULT, log=log)
    else:
        raise KeyError(f"Không có model '{model}'. Có: {', '.join(ALL_MODELS)}")
    k = p["series_id"].map({s: v["load"] for s, v in scales.items() if not s.startswith("_")}).to_numpy(float)
    for q in ("p10", "p50", "p90"):
        p[q] = (p[q].to_numpy(float) * k).astype("float32")
    p = p.sort_values(["series_id", "t", "h"], ignore_index=True)
    out = cache_path(scn, model, split)
    out.parent.mkdir(parents=True, exist_ok=True)
    p.to_parquet(out, index=False)
    log(f"  {model:13s} {len(p):>10,} dòng dự báo, {time.time() - t0:5.1f} s -> {out}")
    return p


def score(pred: pd.DataFrame, df: pd.DataFrame, scales: dict, mu_rho: float, step_s: int) -> pd.DataFrame:
    """Ghép dự báo (đơn vị tải) với tải thật của bước được dự báo rồi tính sai số từng dòng."""
    act = df.loc[~df["filled"], ["series_id", "t", "load"]].copy()
    act["series_id"] = act["series_id"].astype(str)
    p = pred.copy()
    p["t_target"] = p["t"] + pd.to_timedelta((p["h"] - 1) * step_s, unit="s")
    m = p.merge(act.rename(columns={"t": "t_target"}), on=["series_id", "t_target"], how="inner")
    k = m["series_id"].map({s: v["load"] for s, v in scales.items() if not s.startswith("_")}).to_numpy(float)
    load = m["load"].to_numpy(float)
    p10, p50, p90 = (m[q].to_numpy(float) for q in ("p10", "p50", "p90"))
    d = (load - p90) / mu_rho
    return pd.DataFrame({
        "series_id": m["series_id"].to_numpy(), "h": m["h"].to_numpy(),
        "ae": np.abs(p50 - load) / mu_rho, "rel": np.abs(p50 - load) / k,
        "pin90": np.maximum(0.9 * d, -0.1 * d), "in90": (load <= p90).astype(float),
        "below10": (load < p10).astype(float), "width": (p90 - p10) / mu_rho,
    })


def _summ(e: pd.DataFrame, H: int) -> dict:
    return {"n": len(e), "MAE": e["ae"].mean(), "MAE_h1": e.loc[e["h"] == 1, "ae"].mean(),
            f"MAE_h{H}": e.loc[e["h"] == H, "ae"].mean(),
            "MAE_rel": float(e.groupby("series_id")["rel"].mean().median()),
            "pinball90": e["pin90"].mean(), "cov90": e["in90"].mean(), "cov10": e["below10"].mean(),
            "width": e["width"].mean()}


def bench(scn: Scenario, models: list[str], split: str = "val", which: str = "all", H: int = 6,
          use_cache: bool = False, every: int = 1, context: int | None = None, log=print) -> pd.DataFrame:
    """Dự báo (hoặc đọc cache nếu use_cache) rồi chấm điểm theo nhóm institution train / unseen / tất cả.
    Mọi model được chấm trên cùng một tập (institution, origin): nếu một model chỉ có dự báo ở một phần các origin
    (timesfm với every > 1) thì các model khác cũng chỉ được chấm ở các origin đó, để so công bằng."""
    from nfvscale.forecast.neural import NEURAL, model_scales
    ids = _ids(scn, "all")
    log(f"Đọc tải của {len(ids)} institution ({len(scn.train_series)} train, {len(scn.unseen_series)} unseen)...")
    frame = build_frame(scn, ids)
    df, scales = frame
    p = scn.profile
    mu_rho = p.capacity * p.rho_sla
    groups = {"train": set(scn.train_series), "unseen": set(scn.unseen_series), "all": set(ids)}
    groups = {g: v for g, v in groups.items() if v and (which == "all" or g == which)}
    preds = {}
    for model in models:
        path = cache_path(scn, model, split)
        if use_cache and path.exists():
            preds[model] = pd.read_parquet(path)
            log(f"  {model:13s} đọc cache {path}")
        else:
            preds[model] = predict_split(scn, model, split, H, frame=frame, every=every, context=context, log=log)
    # chỉ chấm trên các (institution, origin) mà mọi model đều có
    keys = None
    for pred in preds.values():
        k = pd.MultiIndex.from_frame(pred.loc[pred["h"] == 1, ["series_id", "t"]])
        keys = k if keys is None else keys.intersection(k)
    if every > 1:
        org = split_origins(df, scn, split, every)
        keys = keys[keys.get_level_values(1).isin(org)]
    n_all = max(int((p_["h"] == 1).sum()) for p_ in preds.values())
    if len(keys) < n_all:
        log(f"  Chấm trên {len(keys):,} origin chung của mọi model (trong {n_all:,} origin có thể có).")
    rows = []
    for model, pred in preds.items():
        pred = pred[pd.MultiIndex.from_frame(pred[["series_id", "t"]]).isin(keys)]
        sc = model_scales(scn, model) if model in NEURAL else scales
        sc = {**scales, **{k: v for k, v in sc.items() if k in scales}}
        e = score(pred, df, sc, mu_rho, scn.step_s)
        Hm = int(pred["h"].max())
        for g, members in groups.items():
            sub = e[e["series_id"].isin(members)]
            if len(sub):
                rows.append({"model": model, "series": g, **_summ(sub, Hm)})
    res = pd.DataFrame(rows)
    out = forecast_dir(scn) / f"bench_{split}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out, index=False)
    return res


def checks(res: pd.DataFrame) -> list[tuple[bool | None, str]]:
    """Tiêu chí đạt của bước 5 (chấm trên nhóm 'all', hoặc nhóm duy nhất có)."""
    g = "all" if (res["series"] == "all").any() else res["series"].iloc[0]
    r = res[res["series"] == g].set_index("model")
    out = []
    if {"tft_q", "season_week"} <= set(r.index):
        a, b = r.at["tft_q", "MAE"], r.at["season_week", "MAE"]
        out.append((a < b, f"MAE của tft_q ({a:.3f} instance) thấp hơn season_week ({b:.3f} instance)"))
    for m in ("tft_q", "lstm_q"):
        if m in r.index:
            c = r.at[m, "cov90"]
            out.append((0.85 <= c <= 0.95, f"{m}: tải thật <= P90 ở {c:.1%} số lần (cần 85-95 %)"))
    if {"tft_q", "lstm_q"} <= set(r.index):
        a, b = r.at["tft_q", "MAE"], r.at["lstm_q", "MAE"]
        out.append((None, f"Ghi nhận: {'TFT tốt hơn LSTM' if a < b else 'LSTM tốt hơn hoặc bằng TFT'} theo MAE "
                          f"({a:.3f} so với {b:.3f}); pinball90 {r.at['tft_q', 'pinball90']:.3f} so với "
                          f"{r.at['lstm_q', 'pinball90']:.3f}"))
    if {"tft_q", "timesfm"} <= set(r.index):
        a, b = r.at["tft_q", "MAE"], r.at["timesfm", "MAE"]
        out.append((None, f"Ghi nhận: {'TFT tốt hơn TimesFM' if a < b else 'TimesFM tốt hơn hoặc bằng TFT'} theo MAE "
                          f"({a:.3f} so với {b:.3f}); pinball90 {r.at['tft_q', 'pinball90']:.3f} so với "
                          f"{r.at['timesfm', 'pinball90']:.3f}; P90 phủ {r.at['tft_q', 'cov90']:.1%} so với "
                          f"{r.at['timesfm', 'cov90']:.1%}"))
    if {"tft_q", "tft_q_nocal"} <= set(r.index):
        a, b = r.at["tft_q", "MAE"], r.at["tft_q_nocal", "MAE"]
        out.append((None, f"Ghi nhận: calendar feature {'giúp' if a < b else 'không giúp'} TFT: MAE {a:.3f} có "
                          f"calendar so với {b:.3f} không có ({(b - a) / b:+.1%}); pinball90 "
                          f"{r.at['tft_q', 'pinball90']:.3f} so với {r.at['tft_q_nocal', 'pinball90']:.3f}"))
    simple = [m for m in SIMPLE if m in r.index]
    if simple and "tft_q" in r.index:
        best = min(simple, key=lambda m: r.at[m, "MAE"])
        out.append((None, f"Ghi nhận: bộ đơn giản tốt nhất là {best} (MAE {r.at[best, 'MAE']:.3f}, "
                          f"pinball90 {r.at[best, 'pinball90']:.3f})"))
    return out
