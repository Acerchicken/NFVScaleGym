"""Danh sách bộ dữ liệu. Thêm bộ mới: viết adapter trong nfvscale/data/adapters/ rồi thêm một dòng vào REGISTRY."""
from __future__ import annotations

from nfvscale.data.base import DatasetAdapter, load_processed  # noqa: F401


def _registry():
    from nfvscale.data.adapters.cesnet_agg23 import CesnetAGG23
    from nfvscale.data.adapters.cesnet_ts24 import CesnetTS24
    from nfvscale.data.adapters.vigo_kpi import VigoKPI

    return {
        "cesnet_ts24": lambda **kw: CesnetTS24(**kw),
        "cesnet_agg23": lambda **kw: CesnetAGG23(**kw),
        "vigo_kpi": lambda **kw: VigoKPI(**kw),
    }


def dataset_keys() -> list[str]:
    return list(_registry())


def get_adapter(key: str, **kwargs) -> DatasetAdapter:
    reg = _registry()
    if key not in reg:
        raise KeyError(f"Không có bộ dữ liệu '{key}'. Có: {', '.join(reg)}")
    return reg[key](**{k: v for k, v in kwargs.items() if v is not None})
