"""Dòng lệnh: python -m nfvscale <lệnh> ...  (gõ python -m nfvscale -h để xem tất cả).

Mỗi file trong thư mục này là một nhóm lệnh: hàm cmd_<lệnh> chạy lệnh, hàm register khai báo tham số.
"""
from __future__ import annotations

import argparse
import sys
import warnings

from nfvscale import __version__
from nfvscale.cli import data, demo, evaluate, experiment, forecast, rl, simulator

GROUPS = (data, simulator, evaluate, forecast, rl, experiment, demo)   # thứ tự các lệnh trong -h


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m nfvscale", description="NFVScaleGym")
    p.add_argument("--version", action="version", version=f"nfvscale {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)
    for group in GROUPS:
        group.register(sub)
    return p


def main(argv: list[str] | None = None) -> int:
    # Tiếng Việt vẫn in được khi chuyển hướng ra file trên Windows (bảng mã mặc định không phải UTF-8)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    # cảnh báo của code in gọn một dòng, không kèm đường dẫn file
    warnings.formatwarning = lambda msg, *a, **k: f"CHÚ Ý: {msg}\n"
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)
