"""Danh sách forecaster. Đây là nơi DUY NHẤT khai báo tên model.

Thêm model mới: viết một file trong nfvscale/forecast/models/ (xem models/__init__.py) rồi thêm một dòng vào MODELS.
File này không import torch hay timesfm: module của model chỉ được nạp khi gọi load().
"""
from __future__ import annotations

from dataclasses import dataclass, field
from importlib import import_module

DAY, WEEK = 144, 1008   # số bước 10 phút trong một ngày, một tuần
H_DEFAULT = 6           # số bước dự báo mặc định (1 giờ)


@dataclass(frozen=True)
class ModelEntry:
    kind: str                                    # simple | neural | foundation
    module: str                                  # tên file trong nfvscale/forecast/models/
    params: dict = field(default_factory=dict)   # tham số riêng, để nhiều tên model dùng chung một file

    def load(self):
        return import_module(f"nfvscale.forecast.models.{self.module}")


MODELS = {
    "naive": ModelEntry("simple", "naive"),
    "season_day": ModelEntry("simple", "seasonal", {"lag": DAY}),
    "season_week": ModelEntry("simple", "seasonal", {"lag": WEEK}),
    "holt_winters": ModelEntry("simple", "holt_winters"),
    "tft_q": ModelEntry("neural", "tft"),
    "lstm_q": ModelEntry("neural", "lstm"),
    "tft_q_nocal": ModelEntry("neural", "tft", {"calendar": False}),   # TFT không có calendar feature (TN1)
    "timesfm": ModelEntry("foundation", "timesfm"),
}


def names(kind: str | None = None) -> tuple[str, ...]:
    return tuple(n for n, e in MODELS.items() if kind is None or e.kind == kind)


ALL_MODELS = names()
SIMPLE = names("simple")
NEURAL = names("neural")


def get_model(name: str) -> ModelEntry:
    if name not in MODELS:
        raise KeyError(f"Không có model '{name}'. Có: {', '.join(ALL_MODELS)}")
    return MODELS[name]


def is_tft(name: str) -> bool:
    return name in MODELS and MODELS[name].module == "tft"
