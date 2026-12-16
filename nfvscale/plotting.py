"""Phần thiết lập matplotlib dùng chung cho mọi hình."""
from __future__ import annotations

from pathlib import Path

PALETTE = ["#2a78d6", "#eb6834", "#1f9e74", "#8a5cd1", "#c9a227", "#d6457a", "#4f5b66", "#5bb5e0"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#ecebe6"


def pyplot():
    """matplotlib.pyplot ở chế độ chỉ ghi file (không mở cửa sổ). Nạp trong hàm vì matplotlib nạp chậm."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def hide_spines(ax, *sides: str) -> None:
    for s in sides:
        ax.spines[s].set_visible(False)


def save(fig, path: Path, tight: bool = True, **kw) -> Path:
    """Ghi hình ra file rồi đóng hình."""
    if tight:
        fig.tight_layout()
    fig.savefig(path, **kw)
    pyplot().close(fig)
    return path
