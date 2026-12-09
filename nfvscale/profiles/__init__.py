"""VNF profile (năng lực xử lý, giá, startup time, SLA...) đọc từ file YAML.

Mỗi con số trong YAML có dạng {value, kind, source}. kind là một trong:
  measured   = đo thật trong bài báo hoặc bộ dữ liệu
  derived    = suy ra từ số đo thật bằng một phép tính có ghi rõ
  cited      = lấy từ tài liệu (bảng giá, bài báo dẫn lại), không phải phép đo
  assumed    = giả định của mình, phải có thí nghiệm độ nhạy (quét) đi kèm
  convention = quy ước (cách chia dữ liệu, giới hạn số instance...)
Lệnh `python -m nfvscale provenance` in các số này thành bảng provenance.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import yaml

PROFILE_DIR = Path(__file__).resolve().parent
TEMPLATE_FILE = PROFILE_DIR / "startup_templates.yaml"

KINDS = {
    "measured": "đo thật",
    "derived": "suy ra",
    "cited": "dẫn tài liệu",
    "assumed": "giả định",
    "convention": "quy ước",
}
LN20 = math.log(20.0)     # ≈ 3,0: p95 của trễ M/M/1 = ln(20) × trễ trung bình
Z90 = 1.2815515655446004  # quantile 90 % của phân phối chuẩn


@dataclass(frozen=True)
class Param:
    value: float | None
    kind: str = "assumed"
    source: str = ""


@dataclass(frozen=True)
class StartupSpec:
    """Startup time một instance mới (giây).

    dist = lognormal: bốc ngẫu nhiên, trung vị median_s, 90 % số lần nhanh hơn p90_s.
    dist = fixed: luôn đúng bằng median_s.
    """
    median_s: float
    p90_s: float
    dist: str = "lognormal"
    kind: str = "assumed"
    source: str = ""
    template: str | None = None

    @property
    def sigma(self) -> float:
        """Độ lệch chuẩn của log(d). Ví dụ trung vị 30 s, p90 60 s: ln(60/30)/1,2816 = 0,54."""
        if self.dist == "fixed" or self.p90_s <= self.median_s:
            return 0.0
        return math.log(self.p90_s / self.median_s) / Z90


@dataclass(frozen=True)
class VNFProfile:
    name: str
    load_unit: str
    capacity: float          # mu: năng lực một instance, cùng đơn vị với tải
    price_per_hour: float
    startup: StartupSpec
    sla_kind: str            # latency | utilization
    sla_p95_ms: float | None  # D (chỉ khi sla_kind = latency)
    sla_util_max: float | None  # ngưỡng utilization (chỉ khi sla_kind = utilization)
    max_drop: float          # tỉ lệ packet loss/từ chối phiên tối đa trước khi tính là vi phạm
    base_latency_ms: float
    drain_s: float           # instance bị bớt vẫn tính tiền thêm chừng này giây
    rho_target: float
    min_instances: int
    max_instances: int
    vnf: str = ""
    form: str = ""           # container | vm
    raw: dict = field(default_factory=dict, repr=False, compare=False)

    @property
    def startup_s(self) -> float:
        return self.startup.median_s

    @property
    def rho_sla(self) -> float:
        """Utilization tối đa mỗi instance mà vẫn giữ SLA (CT5).

        latency:     rho_SLA = 1 - ln(20) / (mu * (D - trễ cơ bản)),  D và trễ cơ bản đổi ra giây
        utilization: rho_SLA = ngưỡng utilization ghi trong profile
        """
        if self.sla_kind == "utilization":
            return float(self.sla_util_max)
        budget_s = (self.sla_p95_ms - self.base_latency_ms) / 1000.0
        if budget_s <= 0:
            return 0.0
        return max(0.0, 1.0 - LN20 / (self.capacity * budget_s))

    def param(self, key: str) -> Param:
        """Lấy {value, kind, source} của một tham số theo đường dẫn, ví dụ 'capacity' hay 'sla.latency_p95_ms'."""
        node = self.raw
        for part in key.split("."):
            node = node.get(part) if isinstance(node, dict) else None
        return _param(node)


def _param(node, default_kind: str = "assumed") -> Param:
    if node is None:
        return Param(None)
    if isinstance(node, dict):
        v = node.get("value")
        return Param(None if v is None else float(v), node.get("kind", default_kind), node.get("source", ""))
    return Param(float(node), default_kind, "")


def startup_templates() -> dict:
    return yaml.safe_load(TEMPLATE_FILE.read_text(encoding="utf-8"))


def _startup(raw: dict) -> StartupSpec:
    if "startup" in raw:
        s = dict(raw["startup"] or {})
        tmpl = s.pop("template", None)
        base = {}
        if tmpl:
            tpls = startup_templates()
            if tmpl not in tpls:
                raise KeyError(f"Không có mẫu khởi động '{tmpl}'. Có: {', '.join(tpls)}")
            base = dict(tpls[tmpl])
        base.update(s)  # số ghi trong profile đè lên số của mẫu
        median = float(base["median_s"])
        return StartupSpec(median_s=median, p90_s=float(base.get("p90_s", median)),
                           dist=base.get("dist", "lognormal"), kind=base.get("kind", "assumed"),
                           source=base.get("source", ""), template=tmpl)
    # kiểu cũ (bước 0-1): startup_s: {value: 120}
    p = _param(raw.get("startup_s"))
    return StartupSpec(median_s=p.value or 0.0, p90_s=p.value or 0.0, dist="fixed", kind=p.kind, source=p.source)


def available_profiles() -> list[str]:
    return sorted(p.stem for p in PROFILE_DIR.glob("*.yaml") if p != TEMPLATE_FILE)


def load_profile(name_or_path: str) -> VNFProfile:
    path = Path(name_or_path)
    if not path.suffix:
        path = PROFILE_DIR / f"{name_or_path}.yaml"
    if not path.exists() or path == TEMPLATE_FILE:
        raise FileNotFoundError(f"Không thấy profile '{name_or_path}'. Có sẵn: {', '.join(available_profiles())}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    explore = raw.get("explore", {})
    sla = raw.get("sla", {})
    kind = sla.get("kind", "latency")
    return VNFProfile(
        name=raw["name"],
        vnf=raw.get("vnf", ""),
        form=raw.get("form", ""),
        load_unit=raw["load_unit"],
        capacity=_param(raw["capacity"]).value,
        price_per_hour=_param(raw["price_usd_per_hour"]).value,
        startup=_startup(raw),
        sla_kind=kind,
        sla_p95_ms=_param(sla.get("latency_p95_ms")).value if kind == "latency" else None,
        sla_util_max=_param(sla.get("util_max")).value if kind == "utilization" else None,
        max_drop=_param(sla.get("max_drop", 0.001)).value,
        base_latency_ms=_param(raw.get("base_latency_ms", 0.0)).value,
        drain_s=_param(raw.get("drain_s", 30)).value,
        rho_target=float(explore.get("rho_target", 0.8)),
        min_instances=int(explore.get("min_instances", 3)),
        max_instances=int(explore.get("max_instances", 40)),
        raw=raw,
    )
