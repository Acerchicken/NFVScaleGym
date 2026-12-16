"""Vigo Network Operator KPIs: chỉ số vận hành của một nhà mạng ở Vigo (Tây Ban Nha), bước 5 phút.

Bộ con "sessions" có 21 chuỗi số phiên (session) đang mở; mỗi chuỗi đã được nhà mạng co về thang 0-1000.
Dùng cho scenario B (UPF của 5G: năng lực tính bằng số phiên mỗi máy).
"""
from __future__ import annotations

from typing import Iterator

import pandas as pd

from nfvscale.data import tszoo
from nfvscale.data.base import DatasetAdapter

SUBSETS = ["sessions", "downstream", "internet", "vpn"]


class VigoKPI(DatasetAdapter):
    def __init__(self, subset: str = "sessions", load_feature: str | None = None):
        if subset not in SUBSETS:
            raise ValueError(f"subset phải là một trong {SUBSETS}")
        super().__init__(
            key="vigo_kpi" if subset == "sessions" else f"vigo_kpi_{subset}",
            title=f"Vigo Network Operator KPIs ({subset}, 5 phút)",
            step_s=300,
            load_unit="sessions (thang 0-1000)" if subset == "sessions" else "giá trị KPI (thang 0-1000)",
            load_definition="cột KPI duy nhất của mỗi chuỗi (hoặc cột chọn bằng load_feature)",
            source="Vigo Network Operator KPIs (qua thư viện cesnet-tszoo)",
            size_hint="vài MB",
            options={"subset": subset, "load_feature": load_feature},
        )

    def _open(self, download_source: str = "auto"):
        from cesnet_tszoo.datasets import Vigo_NetworkOperatorKPIs
        return tszoo.get_dataset(Vigo_NetworkOperatorKPIs, download_source=download_source,
                                 subset=self.options["subset"], aggregation="5_minutes")

    def tszoo_target(self):
        from cesnet_tszoo.datasets import Vigo_NetworkOperatorKPIs
        return Vigo_NetworkOperatorKPIs, f"Vigo-NetworkOperatorKPIs-{self.options['subset']}-network_operator-5_minutes"

    def download(self, download_source: str = "auto"):
        return tszoo.dataset_file(self._open(download_source))

    def iter_canonical(self, limit_series: int | None = None) -> Iterator[pd.DataFrame]:
        ds = self._open()
        feats = tszoo.feature_names(ds)
        load_col = self.options["load_feature"] or feats[0]
        if load_col not in feats:
            raise ValueError(f"Không có cột '{load_col}'. Các cột có: {feats}")
        if len(feats) > 1 and not self.options["load_feature"]:
            print(f"[vigo_kpi] Có {len(feats)} cột {feats}; lấy '{load_col}' làm tải chính.")
        self.options["load_feature"] = load_col
        ids = tszoo.ts_ids(ds)[:limit_series] if limit_series else tszoo.ts_ids(ds)
        for raw in tszoo.iter_frames(ds, feats, ids):
            out = pd.DataFrame({
                "series_id": raw["ts_id"].map(lambda i: f"{self.options['subset']}_{i:02d}"),
                "t": pd.to_datetime(raw["unix_time"], unit="s", utc=True),
                "load": raw[load_col].astype("float64"),
            })
            for c in raw.columns:
                if c not in ("ts_id", "unix_time", load_col) and not c.startswith("id_"):
                    out[c] = raw[c]
            yield out
