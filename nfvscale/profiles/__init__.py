"""Hồ sơ VNF (năng lực xử lý, giá, thời gian khởi động...) đọc từ file YAML."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

PROFILE_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class VNFProfile:
    name: str
    load_unit: str
    capacity: float          # mu
    price_per_hour: float
    startup_s: float
    sla_p95_ms: float
    rho_target: float
    min_instances: int
    max_instances: int
    raw: dict


def available_profiles() -> list[str]:
    return sorted(p.stem for p in PROFILE_DIR.glob("*.yaml"))


def load_profile(name_or_path: str) -> VNFProfile:
    path = Path(name_or_path)
    if not path.suffix:
        path = PROFILE_DIR / f"{name_or_path}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Không thấy hồ sơ '{name_or_path}'. Có sẵn: {', '.join(available_profiles())}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    explore = raw.get("explore", {})
    return VNFProfile(
        name=raw["name"],
        load_unit=raw["load_unit"],
        capacity=float(raw["capacity"]["value"]),
        price_per_hour=float(raw["price_usd_per_hour"]["value"]),
        startup_s=float(raw["startup_s"]["value"]),
        sla_p95_ms=float(raw["sla"]["latency_p95_ms"]),
        rho_target=float(explore.get("rho_target", 0.8)),
        min_instances=int(explore.get("min_instances", 3)),
        max_instances=int(explore.get("max_instances", 40)),
        raw=raw,
    )
