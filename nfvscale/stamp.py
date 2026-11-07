"""Dấu vết của một lần chạy: commit git, có sửa chưa commit hay không, phiên bản thư viện, thời điểm.

Mọi file kết quả (meta.json của evaluate, train_info.json của RL, manifest.json của run-exp) ghi kèm dấu vết này,
để sau này biết kết quả nào sinh ra từ code nào.
"""
from __future__ import annotations

import datetime as dt
import platform
import subprocess
from importlib import metadata

from nfvscale import __version__
from nfvscale.paths import REPO_ROOT

PACKAGES = ("numpy", "pandas", "torch", "pytorch-forecasting", "stable-baselines3", "gymnasium", "timesfm")


def _git(*args: str) -> str | None:
    try:
        r = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def git_info() -> dict:
    """commit = mã commit đang checkout; dirty = True nếu có file đã sửa mà chưa commit (kết quả khó tái lập)."""
    commit = _git("rev-parse", "HEAD")
    if commit is None:
        return {"commit": "unknown", "branch": None, "dirty": None}
    status = _git("status", "--porcelain", "--untracked-files=no")
    return {"commit": commit, "branch": _git("rev-parse", "--abbrev-ref", "HEAD"), "dirty": bool(status)}


def versions() -> dict:
    out = {"nfvscale": __version__, "python": platform.python_version()}
    for pkg in PACKAGES:
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    return out


def stamp() -> dict:
    return {"time": dt.datetime.now().astimezone().isoformat(timespec="seconds"), "git": git_info(),
            "versions": versions()}
