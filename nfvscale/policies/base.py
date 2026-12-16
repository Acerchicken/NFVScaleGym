"""Giao diện chung của mọi policy co giãn."""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from nfvscale.env.episode import EpisodeRun


class Policy:
    name = "policy"

    def reset(self, run: EpisodeRun) -> None:
        """Gọi một lần đầu mỗi ngày."""

    def act(self, run: EpisodeRun) -> int:
        """Trả về tổng số instance muốn có ở bước run.t (simulator tự cắt về [c_min, c_max])."""
        raise NotImplementedError
