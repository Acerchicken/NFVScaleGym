"""TimesFM 2.5 của Google: "foundation model" đã train sẵn trên dữ liệu chung, dùng ngay không train lại (zero-shot).

Dùng để so với TFT: model lớn train sẵn (200 triệu tham số) có thắng model nhỏ train riêng trên CESNET
(89 nghìn tham số) không. TimesFM chỉ đọc chuỗi tải quá khứ (mặc định 1.024 bước, hơn 1 tuần một chút), không đọc calendar feature,
không đọc mã institution. Nó trả về trung bình và 9 quantile P10..P90; ở đây lấy P10, P50, P90.

Cài: pip install -e ".[foundation]". Lần chạy đầu tự tải weight (gần 1 GB) từ Hugging Face về thư mục cache.
Máy không có mạng: tải thư mục google/timesfm-2.5-200m-pytorch về rồi đặt biến NFV_TIMESFM=<thư mục đó>.
Giấy phép weight bản 2.5: Apache 2.0.
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd

REPO_ID = "google/timesfm-2.5-200m-pytorch"
CONTEXT_DEFAULT = 1024   # hơn 1 tuần (1.008 bước): thấy được cùng giờ tuần trước
QI = {"p10": 1, "p50": 5, "p90": 9}   # vị trí trong mảng quantile: [trung bình, P10, P20, ..., P90]


def load_timesfm(context: int, H: int, batch_size: int = 64):
    """Nạp TimesFM 2.5 và chuẩn bị dự báo với độ dài nhìn lại context và horizon H."""
    try:
        import timesfm
        import torch
    except ImportError as e:
        raise ImportError('Chưa cài TimesFM. Chạy: pip install -e ".[foundation]"') from e
    torch.set_float32_matmul_precision("high")
    src = os.environ.get("NFV_TIMESFM") or REPO_ID
    # torch.compile cần trình biên dịch C, thường không có trên Windows: tắt đi, chỉ chậm hơn một chút
    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(src, torch_compile=False)
    model.compile(timesfm.ForecastConfig(
        max_context=int(np.ceil(context / 32) * 32), max_horizon=max(128, H), normalize_inputs=True,
        use_continuous_quantile_head=True,
        force_flip_invariance=False,  # tải không âm nên không cần; tắt đi thì nhanh gấp đôi infer_is_positive=True,
        fix_quantile_crossing=True, per_core_batch_size=batch_size))
    return model


def predict_timesfm(df: pd.DataFrame, origins: pd.DatetimeIndex, H: int, context: int = CONTEXT_DEFAULT,
                    batch_size: int = 64, chunk: int = 4096, model=None, log=print) -> pd.DataFrame:
    """Dự báo cho mọi chuỗi trong df tại các origin (bước đầu tiên được dự báo), chỉ dùng dữ liệu trước origin.
    Trả về bảng dài series_id, t, h, p10, p50, p90 trên thang y (tải chia trung vị train), như predict_simple."""
    model = model or load_timesfm(context, H, batch_size)
    piv = df.pivot(index="series_id", columns="time_idx", values="y")
    ids = list(piv.index.astype(str))
    Y = piv.to_numpy(np.float64)
    times = pd.DatetimeIndex(df.drop_duplicates("time_idx").sort_values("time_idx")["t"])
    sel = np.searchsorted(times, origins)
    sel = sel[(sel >= 1) & (sel < len(times))]
    jobs = [(s, i) for s in range(len(ids)) for i in sel]
    out = np.zeros((len(jobs), H, 3), dtype=np.float32)
    t0 = time.time()
    for a in range(0, len(jobs), chunk):
        part = jobs[a:a + chunk]
        inputs = [Y[s, max(0, i - context):i] for s, i in part]
        _, q = model.forecast(H, inputs)
        q = np.asarray(q)[:, :H, :]
        out[a:a + len(part)] = np.stack([q[..., QI[k]] for k in ("p10", "p50", "p90")], axis=-1)
        done = a + len(part)
        rate = done / max(time.time() - t0, 1e-9)
        log(f"    timesfm {done:,}/{len(jobs):,} lần dự báo, {rate:,.0f} lần/giây, "
            f"còn khoảng {(len(jobs) - done) / rate / 60:.1f} phút")
    out = np.maximum(out, 0.0)
    out.sort(axis=-1)  # bảo đảm P10 <= P50 <= P90
    n = len(jobs)
    return pd.DataFrame({
        "series_id": np.repeat([ids[s] for s, _ in jobs], H),
        "t": pd.to_datetime(np.repeat(times[[i for _, i in jobs]].values, H), utc=True),
        "h": np.tile(np.arange(1, H + 1), n),
        "p10": out[:, :, 0].reshape(-1), "p50": out[:, :, 1].reshape(-1), "p90": out[:, :, 2].reshape(-1),
    })
