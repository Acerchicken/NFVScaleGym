"""Lớp mỏng bọc thư viện cesnet-tszoo (pip install cesnet-tszoo).

Thư viện tự tải file HDF5 về <Data>/tszoo/databases/<tên>/ ở lần gọi đầu, có kiểm tra SHA-256,
và thử lần lượt các nguồn: DataZoo của CESNET, Google Drive, Zenodo.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from nfvscale.paths import tszoo_root


def get_dataset(db_cls, download_source: str = "auto", time_based_arg: bool = True, **kwargs):
    """Mở (và tải nếu chưa có) một bộ dữ liệu dạng time_based của cesnet-tszoo.

    CESNET-AGG23 chỉ có dạng time_based nên hàm get_dataset của nó không nhận dataset_type (time_based_arg=False).
    """
    root = tszoo_root()
    root.mkdir(parents=True, exist_ok=True)
    if time_based_arg:
        kwargs["dataset_type"] = "time_based"
    return db_cls.get_dataset(str(root), download_source=download_source, **kwargs)


def dataset_file(ds) -> Path:
    return Path(ds.metadata.dataset_path)


def ts_ids(ds) -> list[int]:
    arr = ds.get_available_ts_indices()
    if getattr(arr, "dtype", None) is not None and arr.dtype.names:
        arr = arr[ds.metadata.ts_id_name] if ds.metadata.ts_id_name in arr.dtype.names else arr[arr.dtype.names[0]]
    return [int(x) for x in np.asarray(arr).ravel()]


def feature_names(ds) -> list[str]:
    skip = {"id_time", "time", ds.metadata.ts_id_name}
    return [f for f in ds.metadata.scalar_features if f not in skip and not f.startswith("id_")]


def iter_frames(ds, features: list[str] | None, ids: list[int], chunk: int = 25) -> Iterator[pd.DataFrame]:
    """Đọc dữ liệu gốc theo từng nhóm chuỗi. Mỗi khung có cột: ts_id, unix_time, <features>.

    default_values=None để ô thiếu thành NaN (thư viện mặc định lấp 0, như thế sẽ che mất lỗ hổng dữ liệu).
    workers=0 để chạy trong tiến trình chính (an toàn trên Windows).
    """
    from cesnet_tszoo.configs import TimeBasedConfig

    id_name = ds.metadata.ts_id_name
    for i in range(0, len(ids), chunk):
        part = ids[i:i + chunk]
        cfg = TimeBasedConfig(
            ts_ids=part,
            features_to_take=features if features else "all",
            default_values=None,
            time_format="unix_time",
            include_time=True,
            include_ts_id=True,
            nan_threshold=1.0,
            all_workers=0,
            init_workers=0,
        )
        ds.set_dataset_config_and_initialize(cfg, display_config_details=None, workers=0)
        df = ds.get_all_df(workers=0)
        df = df.rename(columns={id_name: "ts_id"})
        df["ts_id"] = df["ts_id"].astype("int64")
        yield df


# ---- Tải tay / tải lại nhiều lần khi mạng chập chờn ----
# Thư viện ghi phần đang tải vào <file>.h5.part (nguồn DataZoo) hoặc <file>.h5.part.001, .002 (các mảnh trên Zenodo).
# Lần gọi sau sẽ tải TIẾP từ chỗ dừng, không tải lại từ đầu.

def expected_path(db_cls, name: str) -> Path:
    return tszoo_root() / "tszoo" / "databases" / db_cls.name / f"{name}.h5"


def source_urls(db_cls, name: str) -> list[list[str]]:
    """Mỗi phần tử là một nguồn: danh sách URL (1 URL, hoặc nhiều mảnh phải ghép theo thứ tự)."""
    out = []
    for src in db_cls.get_download_urls(name):
        out.append([src] if isinstance(src, str) else list(src["parts"]))
    return out


def expected_sha256(db_cls, name: str) -> str | None:
    return db_cls.checksums.get(name)


def partial_bytes(db_cls, name: str) -> int:
    """Tổng số byte đã tải dở (để báo tiến độ giữa các lần thử)."""
    target = expected_path(db_cls, name)
    if not target.parent.exists():
        return 0
    return sum(p.stat().st_size for p in target.parent.glob(f"{target.name}.part*"))


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def import_files(db_cls, name: str, files: list[Path]) -> Path:
    """Ghép các file tải tay (theo đúng thứ tự .001, .002...), kiểm SHA-256, rồi đặt vào chỗ thư viện tìm."""
    import os
    import shutil

    target = expected_path(db_cls, name)
    target.parent.mkdir(parents=True, exist_ok=True)
    for f in files:
        if not Path(f).exists():
            raise FileNotFoundError(f"Không thấy file {f}")
    tmp = target.with_name(target.name + ".import")
    with open(tmp, "wb") as out:
        for f in files:
            with open(f, "rb") as part:
                shutil.copyfileobj(part, out, 1 << 20)
    want = expected_sha256(db_cls, name)
    if want:
        got = sha256_file(tmp)
        if got.lower() != want.lower():
            tmp.unlink()
            raise ValueError(f"SHA-256 không khớp (cần {want}, được {got}). File tải tay bị thiếu hoặc sai thứ tự.")
    os.replace(tmp, target)
    return target
