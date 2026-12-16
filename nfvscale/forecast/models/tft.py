"""tft_q và tft_q_nocal: Temporal Fusion Transformer (model chính), dùng bản cài đặt của thư viện pytorch-forecasting.

tft_q_nocal là TFT không có calendar feature (TN1), khai báo bằng calendar = False trong registry.py.
"""
from __future__ import annotations

import torch
from pytorch_forecasting import TemporalFusionTransformer
from pytorch_forecasting.metrics import QuantileLoss

from nfvscale.forecast.neural_common import QUANTILES, prediction_set
from nfvscale.forecast.registry import is_tft
from nfvscale.scenario import Scenario


def net_class():
    return TemporalFusionTransformer


def build_net(training, H: int, n_series: int) -> TemporalFusionTransformer:
    """training: TimeSeriesDataSet của train set (đã chứa H và danh sách chuỗi)."""
    return TemporalFusionTransformer.from_dataset(
        training, hidden_size=32, attention_head_size=2, dropout=0.1, hidden_continuous_size=16,
        loss=QuantileLoss(QUANTILES), learning_rate=3e-3, log_interval=-1, reduce_on_plateau_patience=3)


def forward_quantiles(net, x):
    return net(x)["prediction"]  # forward của TFT đã tự đổi về thang của cột đích (ly)


def explain_tft(scn: Scenario, n_windows: int = 4000, model: str = "tft_q") -> dict:
    """Độ quan trọng của từng biến và attention theo lag, trung bình trên một mẫu window của val set."""
    if not is_tft(model):
        raise ValueError(f"Chỉ TFT có weight chọn biến và attention để đọc, {model} thì không")
    net, ds, df, info = prediction_set(scn, model, list(scn.train_series), *scn.split["val"])
    g = torch.Generator().manual_seed(0)
    sub = torch.utils.data.Subset(ds, torch.randperm(len(ds), generator=g)[:n_windows].tolist())
    dl = torch.utils.data.DataLoader(sub, batch_size=256, collate_fn=ds._collate_fn)
    tot = None
    with torch.no_grad():
        for x, _ in dl:
            r = net.interpret_output(net(x), reduction="sum")
            tot = r if tot is None else {k: tot[k] + r[k] for k in tot}

    def norm(v, names):
        v = v.cpu().numpy().astype(float)
        v = v / v.sum() if v.sum() > 0 else v
        return dict(sorted(zip(names, v), key=lambda kv: -kv[1]))

    att = tot["attention"].cpu().numpy().astype(float)
    att = att / att.sum()
    return {"static": norm(tot["static_variables"], net.static_variables),
            "encoder": norm(tot["encoder_variables"], net.encoder_variables),
            "decoder": norm(tot["decoder_variables"], net.decoder_variables),
            "attention": att, "n_windows": len(sub)}
