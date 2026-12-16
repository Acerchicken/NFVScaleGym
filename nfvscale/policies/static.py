"""Policy static: số instance cố định."""
from __future__ import annotations

from nfvscale.policies.base import Policy


class Static(Policy):
    """Luôn giữ c cần của mức tải P99 train set. Đắt nhất, gần như không vi phạm."""

    def act(self, run):
        return run.data.series.c_static
