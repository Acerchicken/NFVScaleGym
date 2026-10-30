"""Các đường dẫn dùng chung.

Dữ liệu mặc định nằm trong thư mục Data của repo (đã có trong .gitignore).
Muốn để chỗ khác thì đặt biến môi trường NFV_DATA, ví dụ:
    $env:NFV_DATA = "E:\\NFVData"      (PowerShell)
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def data_root() -> Path:
    env = os.environ.get("NFV_DATA")
    return Path(env).expanduser().resolve() if env else REPO_ROOT / "Data"


def tszoo_root() -> Path:
    """Thư mục gốc đưa cho cesnet-tszoo; thư viện tự tạo tszoo/databases/... bên trong."""
    return data_root()


def processed_dir(dataset: str) -> Path:
    return data_root() / "processed" / dataset


def results_root() -> Path:
    env = os.environ.get("NFV_RESULTS")
    return Path(env).expanduser().resolve() if env else REPO_ROOT / "results"
