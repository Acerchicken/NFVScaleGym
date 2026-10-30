"""Tạo file HDF5 giả theo đúng bố cục mà thư viện cesnet-tszoo đọc.

Dùng trong test để chạy thật đường đọc của thư viện mà không cần tải dữ liệu.
Bố cục (suy ra từ cesnet_tszoo/data_models/dataset_metadata.py):
  /times/times_<agg>                 bảng (id_time, time) - time là unix giây
  /<source>/identifiers              bảng (<id_name>,)
  /<source>/id_ranges_agg_<agg>      bảng (<id_name>, start, end) - khoảng dòng của từng chuỗi
  /<source>/agg_<agg>                bảng (id_time, <id_name>, feature...) xếp theo chuỗi rồi theo thời gian
"""
from __future__ import annotations

import os

import numpy as np
import tables as tb


def write_fake_database(path: str, source: str, agg: str, id_name: str,
                        start_unix: int, step_s: int, n_times: int,
                        series: dict[int, dict[str, np.ndarray]],
                        missing: dict[int, list[int]] | None = None) -> str:
    """series: {ts_id: {feature: array dài n_times}}; missing: {ts_id: [id_time bị thiếu]}."""
    missing = missing or {}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    features = sorted(next(iter(series.values())).keys())
    with tb.open_file(path, mode="w") as f:
        times = f.create_table("/times", f"times_{agg}", np.dtype([("id_time", np.uint32), ("time", np.uint32)]),
                               createparents=True)
        times.append(np.array([(i, start_unix + i * step_s) for i in range(n_times)], dtype=times.dtype))

        ids = sorted(series)
        ident = f.create_table(f"/{source}", "identifiers", np.dtype([(id_name, np.uint32)]), createparents=True)
        ident.append(np.array([(i,) for i in ids], dtype=ident.dtype))

        row_dtype = np.dtype([("id_time", np.uint32), (id_name, np.uint32)] + [(c, np.float64) for c in features])
        data = f.create_table(f"/{source}", f"agg_{agg}", row_dtype)
        ranges = []
        cursor = 0
        for ts in ids:
            keep = [t for t in range(n_times) if t not in set(missing.get(ts, []))]
            rows = np.zeros(len(keep), dtype=row_dtype)
            rows["id_time"] = keep
            rows[id_name] = ts
            for c in features:
                rows[c] = np.asarray(series[ts][c])[keep]
            data.append(rows)
            ranges.append((ts, cursor, cursor + len(keep)))
            cursor += len(keep)
        rng = f.create_table(f"/{source}", f"id_ranges_agg_{agg}",
                             np.dtype([(id_name, np.uint32), ("start", np.uint64), ("end", np.uint64)]))
        rng.append(np.array(ranges, dtype=rng.dtype))
    return path
