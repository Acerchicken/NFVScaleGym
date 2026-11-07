"""Bảng dữ liệu cho forecaster: tải đã chuẩn hóa và các calendar feature.

Mỗi dòng là một (institution, bước 10 phút) với các cột:
  y            tải chia cho trung vị tải của chính institution đó trên train set (để institution to, nhỏ cùng thang).
               Ví dụ trung vị train 5.000 pps, tải hiện tại 7.500 pps thì y = 1,5.
  ly           log(1 + y), thang mà model thật sự học và dự báo. Ví dụ y = 1,5 thì ly = 0,92; y = 39 thì ly = 3,7:
               một đỉnh gấp 39 lần trung vị không còn lấn át loss function.
  flows        số luồng, chuẩn hóa cùng cách rồi lấy log(1 + x)
  hour_sin, hour_cos   giờ trong ngày theo giờ Praha, mã hóa thành điểm trên vòng tròn
               (để 23:50 và 00:00 nằm sát nhau, không cách nhau 23 giờ)
  dow_sin, dow_cos     thứ trong tuần, mã hóa cùng cách
  holiday      1 nếu là ngày lễ của Séc
  school_break 1 nếu là kỳ nghỉ của trường đại học (ước lượng: 23/12-1/1 và tháng 7-8)
  series_id, size_class  mã institution và cỡ institution (nhỏ, vừa, lớn), là biến "tĩnh" không đổi theo thời gian
Chỉ dùng trung vị của train set để chuẩn hóa, nên không rò rỉ thông tin của val/test.
"""
from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd

from nfvscale.paths import processed_dir
from nfvscale.scenario import Scenario

TZ = "Europe/Prague"
KNOWN = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "holiday", "school_break"]
UNKNOWN = ["ly", "flows"]   # ly = log(1 + y): model học trên thang log để vài đỉnh rất cao không lấn át
STATIC = ["series_id", "size_class"]
MAX_MISSING = 0.05


def easter(year: int) -> dt.date:
    """Ngày Chủ nhật Phục sinh (thuật toán Gauss/Meeus cho lịch Gregory)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l_ = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l_) // 451
    month = (h + l_ - 7 * m + 114) // 31
    day = ((h + l_ - 7 * m + 114) % 31) + 1
    return dt.date(year, month, day)


def czech_holidays(years) -> set[dt.date]:
    """Ngày lễ nghỉ của Cộng hòa Séc: 13 ngày cố định + Thứ Sáu Tuần Thánh + Thứ Hai Phục sinh."""
    fixed = [(1, 1), (5, 1), (5, 8), (7, 5), (7, 6), (9, 28), (10, 28), (11, 17), (12, 24), (12, 25), (12, 26)]
    out = set()
    for y in years:
        out |= {dt.date(y, m, d) for m, d in fixed}
        e = easter(y)
        out |= {e - dt.timedelta(days=2), e + dt.timedelta(days=1)}
    return out


def school_break(d: dt.date) -> bool:
    """Kỳ nghỉ đại học (giả định): 23/12 đến 1/1, và cả tháng 7, 8."""
    return d.month in (7, 8) or (d.month == 12 and d.day >= 23) or (d.month == 1 and d.day == 1)


def calendar(t: pd.DatetimeIndex | pd.Series) -> pd.DataFrame:
    t = pd.DatetimeIndex(t)
    local = t.tz_convert(TZ)
    h = (local.hour * 60 + local.minute) / 1440.0
    w = local.dayofweek / 7.0
    days = local.date
    hol = czech_holidays(sorted({d.year for d in days}))
    return pd.DataFrame({
        "hour_sin": np.sin(2 * np.pi * h), "hour_cos": np.cos(2 * np.pi * h),
        "dow_sin": np.sin(2 * np.pi * w), "dow_cos": np.cos(2 * np.pi * w),
        "holiday": np.fromiter((d in hol for d in days), float, len(days)),
        "school_break": np.fromiter((school_break(d) for d in days), float, len(days)),
    }, index=t)


def good_series(dataset: str, max_missing: float = MAX_MISSING) -> list[str]:
    """Các chuỗi có ít ô thiếu (dùng để train forecaster), lấy từ kết quả validate nếu có."""
    import pyarrow.parquet as pq
    rep = processed_dir(dataset) / "validate_report.csv"
    if rep.exists():
        r = pd.read_csv(rep)
        if "missing_frac" in r:
            return sorted(r.loc[r["missing_frac"] <= max_missing, "series_id"].astype(str))
    tab = pq.read_table(processed_dir(dataset) / "series.parquet", columns=["series_id", "load"]).to_pandas()
    miss = tab["load"].isna().groupby(tab["series_id"].astype(str)).mean()
    return sorted(miss[miss <= max_missing].index)


def forecast_series(scn: Scenario, max_series: int | None = None) -> list[str]:
    """Chuỗi dùng để train forecaster: mọi chuỗi tốt, bỏ các institution 'unseen' của scenario (không rò rỉ)."""
    cfg = scn.raw.get("forecast", {}) or {}
    if cfg.get("train_series", "all_with_missing_below_5pct") == "all_with_missing_below_5pct":
        ids = good_series(scn.dataset)
    else:
        ids = list(cfg["train_series"])
    if cfg.get("exclude", "unseen") == "unseen":
        ids = [s for s in ids if s not in set(scn.unseen_series)]
    # luôn có mặt các institution train của scenario
    ids = list(dict.fromkeys(list(scn.train_series) + ids))
    return ids[:max_series] if max_series else ids


def build_frame(scn: Scenario, series_ids: list[str], scales: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Bảng dài cho các chuỗi. scales: {series_id: {"load": trung vị, "flows": trung vị, "size": lớp}};
    None thì tính từ train set (chỉ khi train model)."""
    import pyarrow.parquet as pq
    path = processed_dir(scn.dataset) / "series.parquet"
    tab = pq.read_table(path, columns=["series_id", "t", "load", "n_flows"],
                        filters=[("series_id", "in", list(series_ids))]).to_pandas()
    tab["series_id"] = tab["series_id"].astype(str)
    tab["t"] = pd.to_datetime(tab["t"], utc=True)
    step = scn.step_s
    t0 = tab["t"].min()
    grid = pd.date_range(t0, tab["t"].max(), freq=f"{step}s")
    cal = calendar(grid)
    a, b = scn.split["train"]
    new_scales = scales is None
    scales = {} if new_scales else dict(scales)
    frames = []
    for sid, g in tab.groupby("series_id", sort=False):
        g = g.set_index("t").reindex(grid)
        filled = g["load"].isna().to_numpy()
        load = g["load"].interpolate(limit_direction="both").to_numpy(float)
        flows = g["n_flows"].interpolate(limit_direction="both").to_numpy(float)
        if sid not in scales:  # institution chưa thấy khi train: chuẩn hóa bằng trung vị của chính nó trên khoảng train
            tr = (grid >= a) & (grid < b)
            ml = float(np.nanmedian(np.where(tr, load, np.nan)))
            mf = float(np.nanmedian(np.where(tr, flows, np.nan)))
            scales[sid] = {"load": ml if ml > 0 else 1.0, "flows": mf if mf > 0 else 1.0}
        s = scales[sid]
        frames.append(pd.DataFrame({
            "series_id": sid, "t": grid, "time_idx": np.arange(len(grid)),
            "load": load, "y": load / s["load"], "ly": np.log1p(load / s["load"]), "flows": np.log1p(flows / s["flows"]), "filled": filled,
        }))
    df = pd.concat(frames, ignore_index=True)
    df = df.join(cal, on="t")
    # cỡ institution: chia ba nhóm đều nhau theo trung vị tải train (mốc lưu cùng scales để dùng lại lúc dự báo)
    cuts = scales.get("_size_cuts")
    if cuts is None:
        med = np.log10([v["load"] for k, v in scales.items() if not k.startswith("_")])
        cuts = [float(10 ** np.quantile(med, 1 / 3)), float(10 ** np.quantile(med, 2 / 3))]
        scales["_size_cuts"] = cuts
    size = {k: ("small" if v["load"] < cuts[0] else "medium" if v["load"] < cuts[1] else "large")
            for k, v in scales.items() if not k.startswith("_")}
    df["size_class"] = df["series_id"].map(size).astype("category")
    df["series_id"] = df["series_id"].astype("category")
    for c in ["load", "y", "ly", "flows"] + KNOWN:
        df[c] = df[c].astype("float32")
    return df, scales


def save_scales(scales: dict, path) -> None:
    path.write_text(json.dumps(scales, indent=1), encoding="utf-8")


def load_scales(path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
