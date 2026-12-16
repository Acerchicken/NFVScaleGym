"""Phần chung của hai forecaster neural network: TFT (models/tft.py, model chính) và LSTM quantile (models/lstm.py,
mốc so sánh). Cùng đầu vào, cùng loss function; file này lo dataset, train, nạp model và dự báo.

Đầu vào của cả hai (xem features.py):
  nhìn lại 144 bước (1 ngày) của: y (tải chuẩn hóa), flows (số luồng), các calendar feature
  biết trước cho H bước tới: các calendar feature (giờ, thứ, ngày lễ, nghỉ học)
  static feature: mã institution, cỡ institution
Đầu ra: P10, P50, P90 của tải cho H bước tới, học trên thang log(1 + y) rồi đổi ngược lại.
Loss function pinball (CT12):
  L_q = q x (y - ŷ)        nếu tải thật y lớn hơn dự báo ŷ
        (1 - q) x (ŷ - y)  nếu nhỏ hơn
  Ví dụ q = 0,9, ŷ = 100: thật là 120 thì phạt 0,9 x 20 = 18; thật là 80 thì chỉ phạt 0,1 x 20 = 2.
  Vì đoán thấp bị phạt nặng gấp 9 lần đoán cao, model học cách đặt P90 cao hơn 90 % số lần thật.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from nfvscale.forecast.features import KNOWN, build_frame, forecast_series, load_scales, save_scales
from nfvscale.forecast.registry import H_DEFAULT, NEURAL, get_model
from nfvscale.forecast.tables import long_table, time_axis
from nfvscale.paths import runs_root
from nfvscale.scenario import Scenario

ENC = 144
QUANTILES = [0.1, 0.5, 0.9]
LY_MAX = float(np.log1p(200.0))  # chặn dự báo ở 200 lần trung vị, tránh tràn số khi model chưa học xong


def _quiet() -> None:
    """Ẩn các lời nhắc của thư viện không cần xử lý (số worker, khoảng ghi log, institution unseen chưa có mã riêng)."""
    import logging
    import warnings
    for msg in (".*does not have many workers.*", ".*smaller than the logging interval.*",
                ".*is an instance of `nn.Module`.*", ".*unknown classes which were set to NaN.*",
                ".*exists and is not empty.*", ".*predict_dataloader.*", ".*tensorboard.*"):
        warnings.filterwarnings("ignore", message=msg)
    for name in ("lightning.pytorch.utilities.rank_zero", "lightning.pytorch.accelerators.cuda", "lightning.fabric"):
        logging.getLogger(name).setLevel(logging.WARNING)


def runs_dir(scn: Scenario, model: str) -> Path:
    return runs_root() / "forecast" / scn.name / model


def time_index(df: pd.DataFrame, ts: pd.Timestamp) -> int:
    """time_idx của mốc ts trong bảng build_frame (time_idx đếm liên tục từ 0); ts sau mốc cuối thì là chỉ số cuối + 1."""
    return int(time_axis(df).searchsorted(ts))


def known_reals(model: str) -> list[str]:
    """Calendar feature biết trước cho H bước tới. Bản _nocal bỏ hết để đo calendar giúp được bao nhiêu."""
    return list(KNOWN) if get_model(model).params.get("calendar", True) else []


def make_dataset(df: pd.DataFrame, H: int, known: list[str] = KNOWN):
    """known rỗng (bản _nocal): TFT vẫn cần một biến cho phần H bước tới, nên thêm vị trí tương đối của bước
    (relative_time_idx: -144..H-1), biến này không mang thông tin về giờ hay ngày."""
    from pytorch_forecasting import TimeSeriesDataSet
    from pytorch_forecasting.data.encoders import NaNLabelEncoder, TorchNormalizer
    return TimeSeriesDataSet(
        df, time_idx="time_idx", target="ly", group_ids=["series_id"],
        max_encoder_length=ENC, min_encoder_length=ENC, max_prediction_length=H, min_prediction_length=H,
        static_categoricals=["series_id", "size_class"],
        time_varying_known_reals=list(known), time_varying_unknown_reals=["ly", "flows"],
        target_normalizer=TorchNormalizer(method="identity", center=False),
        categorical_encoders={"series_id": NaNLabelEncoder(add_nan=True),
                              "size_class": NaNLabelEncoder(add_nan=True)},
        add_relative_time_idx=not known, add_target_scales=False, add_encoder_length=False,
    )


# ---------------------------------------------------------------------------- train
def train(scn: Scenario, model: str, H: int = H_DEFAULT, quick: bool = False, max_epochs: int | None = None,
          batches_per_epoch: int | None = None, max_series: int | None = None, batch_size: int = 128,
          log=print) -> Path:
    import lightning.pytorch as pl
    import torch
    from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
    from lightning.pytorch.loggers import CSVLogger
    from pytorch_forecasting import TimeSeriesDataSet

    if model not in NEURAL:
        raise KeyError(f"Model '{model}' không phải neural network. Chọn: {', '.join(NEURAL)}")
    _quiet()
    pl.seed_everything(0, workers=True)
    max_epochs = max_epochs or (2 if quick else 30)
    batches_per_epoch = batches_per_epoch or (20 if quick else 300)
    if quick and max_series is None:
        max_series = 20
    ids = forecast_series(scn, max_series)
    log(f"Đọc {len(ids)} chuỗi để train {model} (bỏ {len(scn.unseen_series)} institution 'unseen')...")
    df, scales = build_frame(scn, ids)
    tr_end, val_end = time_index(df, scn.split["train"][1]), time_index(df, scn.split["val"][1])
    training = make_dataset(df[df.time_idx < tr_end], H, known_reals(model))
    validation = TimeSeriesDataSet.from_dataset(training, df[df.time_idx < val_end], min_prediction_idx=tr_end,
                                                stop_randomization=True)
    log(f"  {len(training):,} window train, {len(validation):,} window val; mỗi epoch dùng {batches_per_epoch} batch x "
        f"{batch_size} window bốc ngẫu nhiên")
    tl = training.to_dataloader(train=True, batch_size=batch_size, num_workers=0)
    vl = validation.to_dataloader(train=False, batch_size=512, num_workers=0)

    net = get_model(model).load().build_net(training, H, len(ids))
    log(f"  Số tham số của model: {sum(p.numel() for p in net.parameters()):,}")

    out = runs_dir(scn, model)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = ModelCheckpoint(dirpath=out, filename="best", monitor="val_loss", mode="min", save_top_k=1,
                           enable_version_counter=False)  # train lại thì ghi đè best.ckpt, không sinh best-v1.ckpt
    trainer = pl.Trainer(
        max_epochs=max_epochs, limit_train_batches=batches_per_epoch, limit_val_batches=20 if quick else 100,
        gradient_clip_val=0.1, accelerator="auto", devices=1, enable_model_summary=False,
        callbacks=[ckpt, EarlyStopping(monitor="val_loss", patience=4, mode="min")],
        logger=CSVLogger(out, name="log"), num_sanity_val_steps=0, deterministic=False,
        log_every_n_steps=min(50, batches_per_epoch))
    t0 = time.time()
    trainer.fit(net, tl, vl)
    secs = time.time() - t0
    torch.save(training.get_parameters(), out / "dataset_params.pt")
    save_scales(scales, out / "scales.json")
    info = {"model": model, "H": H, "encoder": ENC, "series": ids, "epochs_run": trainer.current_epoch,
            "batches_per_epoch": batches_per_epoch, "batch_size": batch_size, "train_seconds": round(secs),
            "seconds_per_epoch": round(secs / max(1, trainer.current_epoch), 1), "quick": quick,
            "best_val_loss": float(ckpt.best_model_score) if ckpt.best_model_score is not None else None,
            "checkpoint": str(Path(ckpt.best_model_path).name)}
    (out / "train_info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


def model_scales(scn: Scenario, model: str) -> dict:
    return load_scales(runs_dir(scn, model) / "scales.json")


def load_model(scn: Scenario, model: str):
    import torch
    _quiet()
    d = runs_dir(scn, model)
    if not (d / "best.ckpt").exists():
        raise FileNotFoundError(f"Chưa train {model}. Chạy: python -m nfvscale forecast-train --scenario "
                                f"{scn.name} --model {model}")
    cls = get_model(model).load().net_class()
    info = json.loads((d / "train_info.json").read_text(encoding="utf-8"))
    net = cls.load_from_checkpoint(d / info.get("checkpoint", "best.ckpt"), map_location="cpu")
    net.eval()
    params = torch.load(d / "dataset_params.pt", weights_only=False)
    return net, params, load_scales(d / "scales.json"), info


def prediction_set(scn, model, series_ids, start: pd.Timestamp, end: pd.Timestamp, df: pd.DataFrame | None = None):
    from pytorch_forecasting import TimeSeriesDataSet
    net, params, scales, info = load_model(scn, model)
    if df is None:
        df, _ = build_frame(scn, series_ids, scales)
    a, b = time_index(df, start), time_index(df, end)
    ds = TimeSeriesDataSet.from_parameters(params, df[df.time_idx < b + info["H"] - 1], min_prediction_idx=a,
                                           predict=False, stop_randomization=True)
    return net, ds, df, info


def predict_neural(scn: Scenario, model: str, series_ids: list[str], start: pd.Timestamp, end: pd.Timestamp,
                   batch_size: int = 512, df: pd.DataFrame | None = None, log=None) -> pd.DataFrame:
    """Dự báo tại mọi origin trong [start, end). Trả về bảng dài series_id, t (bước đầu tiên được dự báo),
    h (1..H, bước t + h - 1), p10, p50, p90 (thang y). df: bảng của build_frame nếu đã có sẵn."""
    import torch
    net, ds, df, info = prediction_set(scn, model, series_ids, start, end, df)
    forward = get_model(model).load().forward_quantiles
    dl = ds.to_dataloader(train=False, batch_size=batch_size, num_workers=0)
    outs, idx = [], []
    n_batches, t0 = len(dl), time.time()
    with torch.no_grad():
        for b, (x, _) in enumerate(dl, 1):
            if log and (b % max(1, n_batches // 10) == 0):
                rate = b / (time.time() - t0)
                log(f"    {model}: {b:,}/{n_batches:,} batch, còn khoảng {(n_batches - b) / rate / 60:.0f} phút")
            o = forward(net, x)
            o = torch.expm1(o.clamp(max=LY_MAX))  # thang log(1 + y) -> y
            outs.append(o.cpu().numpy())
            idx.append(ds.x_to_index(x))
    P = np.concatenate(outs)  # (n, H, 3)
    ix = pd.concat(idx, ignore_index=True)
    times = df.drop_duplicates("time_idx").set_index("time_idx")["t"]
    out = long_table(ix["series_id"].astype(str).to_numpy(), times.loc[ix["time_idx"]].to_numpy(), P)
    return out[out["t"] < end]
