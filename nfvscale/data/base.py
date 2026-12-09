"""Lớp dữ liệu chung: mọi bộ dữ liệu được đưa về CÙNG MỘT bảng chuẩn.

Bảng chuẩn (file Data/processed/<bộ dữ liệu>/series.parquet), mỗi dòng là một mốc thời gian của một chuỗi:
    series_id  chuỗi ký tự, ví dụ "inst_0007" (một institution trong CESNET)
    t          thời điểm đầu bước, múi giờ UTC
    load       tải chính, đơn vị ghi trong meta.json (ví dụ pps = gói/giây)
    ...        các cột phụ giữ lại nếu có (n_flows, n_bytes...)
Ô thiếu dữ liệu để NaN, KHÔNG tự lấp: bước validate sẽ báo, bước mô phỏng sau này mới quyết định cách lấp.

Thêm một bộ dữ liệu mới = viết một lớp con của DatasetAdapter rồi đăng ký trong nfvscale/data/__init__.py.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import pandas as pd

from nfvscale import __version__
from nfvscale.paths import processed_dir

CANON_COLUMNS = ["series_id", "t", "load"]


@dataclass
class DatasetAdapter:
    key: str                 # tên dùng trên dòng lệnh
    title: str
    step_s: int              # độ dài một bước thời gian (giây)
    load_unit: str
    load_definition: str     # tải chính được tính thế nào từ raw data
    source: str              # trích dẫn / đường dẫn origin
    size_hint: str           # dung lượng tải về ước chừng
    options: dict = field(default_factory=dict)

    def download(self, download_source: str = "auto") -> Path:
        """Tải raw data về Data/ (bỏ qua nếu đã có). Trả về đường dẫn file."""
        raise NotImplementedError

    def iter_canonical(self, limit_series: int | None = None) -> Iterator[pd.DataFrame]:
        """Sinh ra từng khúc bảng chuẩn (để không phải nạp hết vào RAM một lúc)."""
        raise NotImplementedError

    def tszoo_target(self):
        """(lớp cơ sở dữ liệu của cesnet-tszoo, tên file không có .h5) cho các lệnh urls / import-file."""
        raise NotImplementedError(f"{self.key} không tải qua cesnet-tszoo")

    # ---- phần chung cho mọi bộ dữ liệu ----
    def prepare(self, limit_series: int | None = None) -> Path:
        """Ghi bảng chuẩn ra parquet theo từng khúc (RAM chỉ cần đủ cho một khúc)."""
        import pyarrow as pa
        import pyarrow.parquet as pq

        out = processed_dir(self.key)
        out.mkdir(parents=True, exist_ok=True)
        tmp = out / "series.parquet.tmp"
        t0 = time.time()
        writer, schema = None, None
        series, n_rows, n_nan = set(), 0, 0
        t_min, t_max = None, None
        grid = {"max_shift_s": 0, "slots_added": 0, "duplicates_dropped": 0}
        try:
            for chunk in self.iter_canonical(limit_series=limit_series):
                chunk, info = regularize(finalize_canonical(chunk), self.step_s)
                grid["max_shift_s"] = max(grid["max_shift_s"], info["max_shift_s"])
                grid["slots_added"] += info["slots_added"]
                grid["duplicates_dropped"] += info["duplicates_dropped"]
                table = pa.Table.from_pandas(chunk, preserve_index=False)
                if writer is None:
                    schema = table.schema
                    writer = pq.ParquetWriter(tmp, schema)
                writer.write_table(table.cast(schema))
                series.update(chunk["series_id"].unique())
                n_rows += len(chunk)
                n_nan += int(chunk["load"].isna().sum())
                t_min = chunk["t"].min() if t_min is None else min(t_min, chunk["t"].min())
                t_max = chunk["t"].max() if t_max is None else max(t_max, chunk["t"].max())
        finally:
            if writer is not None:
                writer.close()
        if writer is None:
            raise RuntimeError(f"{self.key}: không đọc được dòng dữ liệu nào")
        tmp.replace(out / "series.parquet")
        meta = {
            "dataset": self.key,
            "title": self.title,
            "step_s": self.step_s,
            "load_unit": self.load_unit,
            "load_definition": self.load_definition,
            "source": self.source,
            "options": self.options,
            "n_series": len(series),
            "n_rows": n_rows,
            "t_start": str(t_min),
            "t_end": str(t_max),
            "missing_fraction": n_nan / n_rows,
            "grid": grid,
            "extra_columns": [c for c in schema.names if c not in CANON_COLUMNS],
            "limit_series": limit_series,
            "nfvscale_version": __version__,
            "created_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
            "prepare_seconds": round(time.time() - t0, 1),
        }
        (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        return out


def finalize_canonical(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in CANON_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Bảng chuẩn thiếu cột {missing}")
    df = df.copy()
    df["series_id"] = df["series_id"].astype(str)
    df["t"] = pd.to_datetime(df["t"], utc=True)
    df["load"] = df["load"].astype("float64")
    extras = [c for c in df.columns if c not in CANON_COLUMNS]
    df = df[CANON_COLUMNS + extras].sort_values(["series_id", "t"], kind="stable").reset_index(drop=True)
    return df


def regularize(df: pd.DataFrame, step_s: int) -> tuple[pd.DataFrame, dict]:
    """Đưa mọi chuỗi về lưới thời gian đều step_s giây.

    Dữ liệu thật không nằm đúng lưới: ví dụ CESNET-TimeSeries24 có mốc 00:03:49, 00:13:49... rồi giữa chừng đổi
    sang :04:56 và :00:52, và có vài window 10 phút bị mất hẳn (đêm đổi giờ 29/10/2023 mất 6 window).
    Cách xử lý:
      1. làm tròn xuống mỗi mốc về đầu ô step_s chứa nó (00:03:49 -> 00:00:00), lệch tối đa < step_s;
      2. nếu hai mốc rơi vào cùng một ô thì giữ mốc đầu (đếm vào duplicates_dropped);
      3. chèn các ô bị mất với giá trị NaN (đếm vào slots_added), để mỗi chuỗi liên tục từ đầu đến cuối.
    """
    freq = f"{step_s}s"
    t_new = df["t"].dt.floor(freq)
    shift = (df["t"] - t_new).dt.total_seconds()
    df = df.assign(t=t_new)
    dup = df.duplicated(["series_id", "t"], keep="first")
    df = df[~dup]
    parts, added = [], 0
    for sid, g in df.groupby("series_id", sort=True):
        full = pd.date_range(g["t"].iloc[0], g["t"].iloc[-1], freq=freq)
        added += len(full) - len(g)
        g = g.set_index("t").reindex(full)
        g.index.name = "t"
        g["series_id"] = sid
        parts.append(g.reset_index())
    out = pd.concat(parts, ignore_index=True)[df.columns]
    info = {"max_shift_s": int(shift.max()) if len(shift) else 0,
            "slots_added": int(added), "duplicates_dropped": int(dup.sum())}
    return out, info


def load_processed(dataset: str, columns: list[str] | None = None) -> tuple[pd.DataFrame, dict]:
    """Đọc bảng chuẩn. columns=None đọc mọi cột; series_id được đọc dạng category cho đỡ RAM."""
    import pyarrow.parquet as pq

    d = processed_dir(dataset)
    path, mj = d / "series.parquet", d / "meta.json"
    if not path.exists():
        raise FileNotFoundError(f"Chưa có {path}. Chạy trước: python -m nfvscale prepare {dataset}")
    df = pq.read_table(path, columns=columns, read_dictionary=["series_id"]).to_pandas()
    if "t" in df:
        df["t"] = pd.to_datetime(df["t"], utc=True)
    meta = json.loads(mj.read_text(encoding="utf-8"))
    return df, meta
