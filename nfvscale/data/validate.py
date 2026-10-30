"""Kiểm tra chất lượng bảng chuẩn trước khi đưa vào mô phỏng.

Mức ERROR (dữ liệu hỏng, phải sửa trước khi đi tiếp):
  - trùng mốc thời gian trong một chuỗi
  - khoảng cách giữa hai mốc liên tiếp khác step_s (lưới thời gian không đều)
  - tải âm
Mức WARN (chuỗi dùng được nhưng cần biết; bước explore sẽ loại chuỗi thiếu nhiều hoặc toàn NaN):
  - missing:   tỉ lệ ô NaN > 1 %
  - zeros:     số 0 "lạc loài" (hai bên đều > 0), dấu hiệu bộ thu bị mất dữ liệu rồi ghi 0
  - flat:      đoạn đứng yên dài nhất (cùng một giá trị) kéo dài >= 1 giờ
  - jumps:     điểm lớn gấp >= 10 lần, hoặc nhỏ hơn 1/10, so với trung vị 1 ngày quanh nó, chiếm > 0,1 % số điểm
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from nfvscale.paths import processed_dir

MISSING_WARN = 0.01
JUMP_FACTOR = 10.0
JUMP_WARN = 0.001
FLAT_WARN_S = 3600


def _longest_run(values: np.ndarray) -> int:
    v = values[~np.isnan(values)]
    if len(v) == 0:
        return 0
    change = np.flatnonzero(np.diff(v) != 0)
    edges = np.concatenate(([-1], change, [len(v) - 1]))
    return int(np.diff(edges).max())


def check_series(sid: str, g: pd.DataFrame, step_s: int) -> dict:
    x = g["load"].to_numpy(dtype="float64")
    t = g["t"].to_numpy()
    n = len(x)
    row: dict = {"series_id": sid, "n": n}
    errors, warns = [], []

    dup = int(pd.Series(t).duplicated().sum())
    dt = np.diff(t).astype("timedelta64[s]").astype("int64") if n > 1 else np.array([], dtype="int64")
    irregular = int((dt != step_s).sum())
    neg = int(np.nansum(x < 0))
    miss = float(np.isnan(x).mean()) if n else 1.0
    row.update(duplicates=dup, irregular_steps=irregular, negatives=neg, missing_frac=round(miss, 5))
    if dup:
        errors.append(f"{dup} mốc trùng")
    if irregular:
        errors.append(f"{irregular} bước lệch lưới {step_s}s")
    if neg:
        errors.append(f"{neg} giá trị âm")
    if miss >= 1.0:
        warns.append("toàn NaN (explore sẽ loại)")

    prev_, next_ = np.roll(x, 1), np.roll(x, -1)
    inner = np.zeros(n, dtype=bool)
    inner[1:-1] = True
    zeros = int(np.sum(inner & (x == 0) & (prev_ > 0) & (next_ > 0)))
    flat_steps = _longest_run(x)
    day = max(3, int(round(86400 / step_s)) | 1)
    med = pd.Series(x).rolling(day, center=True, min_periods=day // 4).median().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = x / med
    jumps = int(np.sum((med > 0) & ((ratio >= JUMP_FACTOR) | (ratio <= 1 / JUMP_FACTOR))))
    row.update(isolated_zeros=zeros, longest_flat_h=round(flat_steps * step_s / 3600, 2), jumps=jumps)
    if miss > MISSING_WARN and miss < 1.0:
        warns.append(f"thiếu {miss:.1%}")
    if zeros:
        warns.append(f"{zeros} số 0 lạc loài")
    if flat_steps * step_s >= FLAT_WARN_S:
        warns.append(f"đứng yên {flat_steps * step_s / 3600:.1f} giờ")
    if n and jumps / n > JUMP_WARN:
        warns.append(f"{jumps} điểm nhảy bất thường")

    row["level"] = "ERROR" if errors else ("WARN" if warns else "OK")
    row["notes"] = "; ".join(errors + warns)
    return row


def validate(df: pd.DataFrame, meta: dict) -> pd.DataFrame:
    step_s = int(meta["step_s"])
    rows = [check_series(sid, g, step_s) for sid, g in df.groupby("series_id", sort=True, observed=True)]
    return pd.DataFrame(rows)


def run(dataset: str, df: pd.DataFrame, meta: dict) -> tuple[pd.DataFrame, dict]:
    rep = validate(df, meta)
    counts = rep["level"].value_counts().to_dict()
    summary = {
        "dataset": dataset,
        "n_series": int(len(rep)),
        "OK": int(counts.get("OK", 0)),
        "WARN": int(counts.get("WARN", 0)),
        "ERROR": int(counts.get("ERROR", 0)),
        "missing_fraction_overall": float(df["load"].isna().mean()),
        "passed": int(counts.get("ERROR", 0)) == 0,
    }
    out = processed_dir(dataset)
    rep.to_csv(out / "validate_report.csv", index=False, encoding="utf-8-sig")
    (out / "validate.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return rep, summary
