"""CESNET-TimeSeries24: lưu lượng thật của 283 institution trong mạng nghiên cứu CESNET (Séc).

Bước 10 phút, 9/10/2023 - 14/7/2024. Một chuỗi = một institution (trường đại học, viện...).
Tải chính: load = n_packets / 600, tức số gói tin trung bình mỗi giây trong 10 phút đó.
Ví dụ: n_packets = 7.800.000 gói trong 10 phút -> load = 7.800.000 / 600 = 13.000 pps,
đúng bằng năng lực một máy t2.micro chạy tường lửa.
"""
from __future__ import annotations

from typing import Iterator

import pandas as pd

from nfvscale.data import tszoo
from nfvscale.data.base import DatasetAdapter

FEATURES = ["n_packets", "n_flows", "n_bytes"]


class CesnetTS24(DatasetAdapter):
    def __init__(self, source_type: str = "institutions"):
        super().__init__(
            key="cesnet_ts24",
            title="CESNET-TimeSeries24 (institution, 10 phút)",
            step_s=600,
            load_unit="pps",
            load_definition="n_packets / 600",
            source="Koumar et al., Scientific Data 2025; https://zenodo.org/records/13382427 (qua thư viện cesnet-tszoo)",
            size_hint="khoảng 1 GB",
            options={"source_type": source_type, "aggregation": "10_minutes"},
        )

    def _open(self, download_source: str = "auto"):
        from cesnet_tszoo.datasets import CESNET_TimeSeries24
        return tszoo.get_dataset(CESNET_TimeSeries24, download_source=download_source,
                                 source_type=self.options["source_type"], aggregation="10_minutes")

    def tszoo_target(self):
        from cesnet_tszoo.datasets import CESNET_TimeSeries24
        # Bộ này đặt tên file theo kiểu cũ: 10_minutes -> "minutes"
        return CESNET_TimeSeries24, f"CESNET-TimeSeries24-{self.options['source_type']}-minutes"

    def download(self, download_source: str = "auto"):
        return tszoo.dataset_file(self._open(download_source))

    def iter_canonical(self, limit_series: int | None = None) -> Iterator[pd.DataFrame]:
        ds = self._open()
        ids = tszoo.ts_ids(ds)[:limit_series] if limit_series else tszoo.ts_ids(ds)
        for raw in tszoo.iter_frames(ds, FEATURES, ids):
            yield pd.DataFrame({
                "series_id": raw["ts_id"].map(lambda i: f"inst_{i:04d}"),
                "t": pd.to_datetime(raw["unix_time"], unit="s", utc=True),
                "load": raw["n_packets"] / self.step_s,
                "n_flows": raw["n_flows"],
                "n_bytes": raw["n_bytes"],
            })
