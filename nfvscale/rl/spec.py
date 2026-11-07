"""Tên một cấu hình RL và nơi lưu model của nó.

Cú pháp: <algo>[:<obs>][@<tag>]
  algo   ppo | ppo_lag | dqn | a2c
  obs    base (mặc định: không có dự báo) | fcast:<model> (thêm P50, P90 dự báo, ví dụ fcast:tft_q, fcast:perfect)
  tag    nhãn tự đặt để phân biệt các lần train khác tham số, ví dụ ppo:base@wv20 (train với w_v = 20)
Ví dụ: ppo:base, ppo:fcast:tft_q, dqn, a2c:fcast:tft_q, ppo_lag:fcast:tft_q, ppo:fcast:tft_q@wv5.

Model lưu ở runs/rl/<scenario>/<thư mục>/seed<k>/, thư mục = tên với ":" đổi thành "-" (Windows không cho ":"),
ví dụ runs/rl/A_fw_cesnet/ppo-fcast-tft_q/seed0/model_best.zip.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from nfvscale.paths import rl_root

ALGOS = ("ppo", "ppo_lag", "dqn", "a2c")


@dataclass(frozen=True)
class RLSpec:
    algo: str
    obs: str = "base"
    tag: str = ""

    @classmethod
    def parse(cls, text: str) -> RLSpec:
        body, _, tag = text.partition("@")
        algo, _, obs = body.partition(":")
        if algo not in ALGOS:
            raise KeyError(f"Không có thuật toán RL '{algo}'. Có: {', '.join(ALGOS)}")
        obs = obs or "base"
        if obs != "base" and not (obs.startswith("fcast:") and len(obs) > len("fcast:")):
            raise ValueError(f"Quan sát '{obs}' không hợp lệ: dùng base hoặc fcast:<model>, ví dụ fcast:tft_q")
        return cls(algo, obs, tag)

    @property
    def forecast(self) -> str | None:
        """Tên forecaster đưa vào quan sát, None nếu obs = base."""
        return self.obs.split(":", 1)[1] if self.obs.startswith("fcast:") else None

    @property
    def lagrangian(self) -> bool:
        return self.algo == "ppo_lag"

    @property
    def sb3_algo(self) -> str:
        return "ppo" if self.lagrangian else self.algo

    def __str__(self) -> str:
        return f"{self.algo}:{self.obs}" + (f"@{self.tag}" if self.tag else "")

    @property
    def dirname(self) -> str:
        return str(self).replace(":", "-")

    def run_dir(self, scenario: str) -> Path:
        return rl_root() / scenario / self.dirname

    def seed_dir(self, scenario: str, seed: int) -> Path:
        return self.run_dir(scenario) / f"seed{seed}"

    def trained_seeds(self, scenario: str) -> list[int]:
        d = self.run_dir(scenario)
        if not d.exists():
            return []
        return sorted(int(p.name[4:]) for p in d.glob("seed*") if (p / "model_best.zip").exists())


def is_rl(spec: str) -> bool:
    return spec.partition("@")[0].partition(":")[0] in ALGOS
