"""lstm_q: LSTM quantile tự viết, làm mốc so sánh cho TFT.

Đọc đúng cùng các batch dữ liệu mà pytorch-forecasting tạo cho TFT (xem neural_common.py), nên chắc chắn hai model
nhìn cùng một thứ.
"""
from __future__ import annotations

import lightning.pytorch as pl
import torch
from torch import nn

from nfvscale.forecast.features import KNOWN
from nfvscale.forecast.neural_common import QUANTILES


class QuantileLSTM(pl.LightningModule):
    """LSTM đọc 144 bước quá khứ, cộng thêm calendar feature của H bước tới, ra P10/P50/P90 cho H bước.
    Ba quantile được ép luôn theo thứ tự P10 ≤ P50 ≤ P90."""

    def __init__(self, n_reals: int, dec_idx: list[int], n_series: int, n_size: int, H: int,
                 hidden: int = 64, emb: int = 8, lr: float = 3e-3):
        super().__init__()
        self.save_hyperparameters()
        self.emb_s, self.emb_z = nn.Embedding(n_series + 1, emb), nn.Embedding(n_size + 1, 3)
        self.lstm = nn.LSTM(n_reals + emb + 3, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + H * len(dec_idx) + emb + 3, hidden), nn.ReLU(),
                                  nn.Linear(hidden, H * 3))
        self.q = torch.tensor(QUANTILES)

    def forward(self, x):
        cats = x["encoder_cat"][:, 0, :]
        e = torch.cat([self.emb_s(cats[:, 0]), self.emb_z(cats[:, 1])], dim=-1)
        enc = torch.cat([x["encoder_cont"], e[:, None, :].expand(-1, x["encoder_cont"].shape[1], -1)], -1)
        _, (h, _) = self.lstm(enc)
        dec = x["decoder_cont"][..., self.hparams.dec_idx].flatten(1)
        raw = self.head(torch.cat([h[-1], dec, e], -1)).view(-1, self.hparams.H, 3)
        mid = raw[..., 1:2]
        lo = mid - nn.functional.softplus(raw[..., 0:1])
        hi = mid + nn.functional.softplus(raw[..., 2:3])
        return torch.cat([lo, mid, hi], -1)  # thang log(1 + y)

    def _loss(self, batch):
        x, (y, _) = batch
        target = y[..., None]  # đã ở thang log(1 + y)
        pred = self(x)
        d = target - pred
        q = self.q.to(pred.device)
        return torch.maximum(q * d, (q - 1) * d).mean()

    def training_step(self, batch, _):
        loss = self._loss(batch)
        self.log("train_loss", loss, prog_bar=True, batch_size=batch[0]["encoder_cont"].shape[0])
        return loss

    def validation_step(self, batch, _):
        self.log("val_loss", self._loss(batch), prog_bar=True, batch_size=batch[0]["encoder_cont"].shape[0])

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)


def net_class():
    return QuantileLSTM


def build_net(training, H: int, n_series: int) -> QuantileLSTM:
    """training: TimeSeriesDataSet của train set; n_series: số chuỗi dùng để train."""
    reals = list(training.reals)
    return QuantileLSTM(n_reals=len(reals), dec_idx=[reals.index(k) for k in KNOWN],
                        n_series=n_series + 1, n_size=3 + 1, H=H)


def forward_quantiles(net, x):
    return net(x)
