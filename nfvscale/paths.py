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
    """Root folder đưa cho cesnet-tszoo; thư viện tự tạo tszoo/databases/... bên trong."""
    return data_root()


def processed_dir(dataset: str) -> Path:
    return data_root() / "processed" / dataset


def results_root() -> Path:
    env = os.environ.get("NFV_RESULTS")
    return Path(env).expanduser().resolve() if env else REPO_ROOT / "results"


def runs_root() -> Path:
    """Model đã train (forecaster, RL). Đặt chỗ khác bằng biến NFV_RUNS."""
    env = os.environ.get("NFV_RUNS")
    return Path(env).expanduser().resolve() if env else REPO_ROOT / "runs"


def rl_root() -> Path:
    """Model RL: runs/rl. run-exp --quick đặt NFV_RL_ROOT sang chỗ khác để bản thử không ghi đè bản thật."""
    env = os.environ.get("NFV_RL_ROOT")
    return Path(env).expanduser().resolve() if env else runs_root() / "rl"
