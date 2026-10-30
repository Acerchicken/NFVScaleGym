"""CESNET-AGG23: tổng lưu lượng toàn mạng trục CESNET2, bước 1 phút, 25/2 - 3/5/2023.

Chỉ có 1 chuỗi. Dùng cho kịch bản C (bước 1 phút) và để lấy mẫu dao động bên trong 10 phút cho kịch bản A.
Tải chính: load = packets / 60 (gói/giây). Cột packet_rate của bộ dữ liệu được giữ lại để đối chiếu.
"""
from __future__ import annotations

from typing import Iterator

import pandas as pd

from nfvscale.data import tszoo
from nfvscale.data.base import DatasetAdapter

FEATURES = ["packets", "packet_rate", "bytes", "no_flows"]


class CesnetAGG23(DatasetAdapter):
    def __init__(self):
        super().__init__(
            key="cesnet_agg23",
            title="CESNET-AGG23 (toàn mạng CESNET2, 1 phút)",
            step_s=60,
            load_unit="pps",
            load_definition="packets / 60",
            source="Koumar et al., CESNET-AGG23, Zenodo 2023 (qua thư viện cesnet-tszoo)",
            size_hint="khoảng vài chục MB",
        )

    def _open(self, download_source: str = "auto"):
        from cesnet_tszoo.datasets import CESNET_AGG23
        return tszoo.get_dataset(CESNET_AGG23, download_source=download_source, time_based_arg=False)

    def tszoo_target(self):
        from cesnet_tszoo.datasets import CESNET_AGG23
        return CESNET_AGG23, "CESNET-AGG23-CESNET2-minute"

    def download(self, download_source: str = "auto"):
        return tszoo.dataset_file(self._open(download_source))

    def iter_canonical(self, limit_series: int | None = None) -> Iterator[pd.DataFrame]:
        ds = self._open()
        for raw in tszoo.iter_frames(ds, FEATURES, tszoo.ts_ids(ds)):
            yield pd.DataFrame({
                "series_id": "cesnet2",
                "t": pd.to_datetime(raw["unix_time"], unit="s", utc=True),
                "load": raw["packets"] / self.step_s,
                "packet_rate": raw["packet_rate"],
                "no_flows": raw["no_flows"],
                "bytes": raw["bytes"],
            })
