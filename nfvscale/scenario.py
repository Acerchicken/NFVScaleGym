"""Đọc file cấu hình scenario (configs/scenarios/*.yaml) và lấy chuỗi tải của một institution cho một tập (train/val/test)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from nfvscale.paths import REPO_ROOT, processed_dir
from nfvscale.profiles import VNFProfile, load_profile

SCENARIO_DIR = REPO_ROOT / "configs" / "scenarios"
MAX_INTERP_STEPS = 6  # khoảng trống <= 6 bước (1 giờ ở scenario A) thì nội suy thẳng


@dataclass
class Scenario:
    name: str
    dataset: str
    profile: VNFProfile
    step_s: int
    split: dict[str, tuple[pd.Timestamp, pd.Timestamp]]
    train_series: list[str]
    unseen_series: list[str]
    intrastep: dict = field(default_factory=dict)
    c_min: int = 1
    c_max_factor: float = 1.5
    mu_scale: float = 1.0       # năng lực thật / năng lực ghi trong profile (TN6); policy không biết số này
    overrides: dict = field(default_factory=dict)  # các tham số đã ghi đè so với file YAML (xem with_overrides)
    raw: dict = field(default_factory=dict, repr=False)

    @property
    def all_series(self) -> list[str]:
        return list(self.train_series) + list(self.unseen_series)

    def make_intrastep(self, amplify: float | None = None):
        from nfvscale.sim.intrastep import IntraStep
        src = self.intrastep.get("source")
        if not src:
            return IntraStep.flat(self.step_s // 60)
        amp = self.intrastep.get("amplify", 1.0) if amplify is None else amplify
        return IntraStep.from_dataset(src, self.step_s, amp)


OVERRIDES = {
    "startup_s": "trung vị startup time (giây); p90 giữ đúng tỉ lệ p90/trung vị của profile; 0 = khởi động tức thì",
    "sla_ms": "ngưỡng p95 latency D của SLA (ms)",
    "amplify": "hệ số khuếch đại intra-step fluctuation (1 = như dữ liệu thật)",
    "mu_scale": "năng lực thật của instance so với profile (0,8 = chậm hơn 20 %), policy không biết",
}


def with_overrides(scn: Scenario, **kw) -> Scenario:
    """Bản sao của scenario với vài tham số đổi khác, cho thí nghiệm độ nhạy (TN3, TN6). Tên giữ nguyên để
    vẫn dùng chung cache dự báo và model RL của scenario gốc. Ví dụ: with_overrides(scn, startup_s=300)."""
    bad = set(kw) - set(OVERRIDES)
    if bad:
        raise KeyError(f"Không ghi đè được {', '.join(sorted(bad))}. Có: {', '.join(OVERRIDES)}")
    p, intra, mu_scale = scn.profile, dict(scn.intrastep), scn.mu_scale
    if "startup_s" in kw:
        s, med = p.startup, float(kw["startup_s"])
        ratio = s.p90_s / s.median_s if s.median_s > 0 else 1.0
        dist = "fixed" if med == 0 else s.dist
        p = replace(p, startup=replace(s, median_s=med, p90_s=med * ratio, dist=dist, kind="assumed"))
    if "sla_ms" in kw:
        if p.sla_kind != "latency":
            raise ValueError(f"Profile {p.name} dùng SLA theo utilization, không có ngưỡng latency để đổi")
        p = replace(p, sla_p95_ms=float(kw["sla_ms"]))
        if p.rho_sla <= 0.05:
            raise ValueError(f"SLA {kw['sla_ms']} ms quá chặt với mu = {p.capacity:g}: rho_SLA = {p.rho_sla:.3f}")
    if "amplify" in kw:
        intra["amplify"] = float(kw["amplify"])
    if "mu_scale" in kw:
        mu_scale = float(kw["mu_scale"])
    return replace(scn, profile=p, intrastep=intra, mu_scale=mu_scale, overrides={**scn.overrides, **kw})


def scenario_names() -> list[str]:
    return sorted(p.stem for p in SCENARIO_DIR.glob("*.yaml"))


def load_scenario(name_or_path: str) -> Scenario:
    path = Path(name_or_path)
    if not path.suffix:
        path = SCENARIO_DIR / f"{name_or_path}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Không thấy scenario '{name_or_path}'. Có: {', '.join(scenario_names())}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    split = {k: (pd.Timestamp(v[0], tz="UTC"), pd.Timestamp(v[1], tz="UTC")) for k, v in raw["split"].items()}
    lim = raw.get("instances", {})
    return Scenario(
        name=raw["name"], dataset=raw["dataset"], profile=load_profile(raw["vnf"]), step_s=int(raw["step_s"]),
        split=split, train_series=list(raw["series"].get("train", [])),
        unseen_series=list(raw["series"].get("unseen", []) or []),
        intrastep=raw.get("intrastep", {}) or {},
        c_min=int(lim.get("c_min", 1)), c_max_factor=float(lim.get("c_max_factor", 1.5)), raw=raw,
    )


def read_series(dataset: str, series_ids: list[str]) -> pd.DataFrame:
    """Chỉ đọc các chuỗi cần (không đọc cả 11 triệu dòng)."""
    import pyarrow.parquet as pq
    path = processed_dir(dataset) / "series.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Chưa có {path}. Chạy trước: python -m nfvscale prepare {dataset}")
    tab = pq.read_table(path, columns=["series_id", "t", "load"], filters=[("series_id", "in", list(series_ids))])
    df = tab.to_pandas()
    df["series_id"] = df["series_id"].astype(str)
    df["t"] = pd.to_datetime(df["t"], utc=True)
    return df


def series_load(scn: Scenario, sid: str, split: str | None = None, df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Tải của một institution trên lưới thời gian đều, cột load và filled (True = ô thiếu đã được điền).

    Khoảng trống ngắn (<= 6 bước) nội suy thẳng; dài hơn thì lấy giá trị cùng giờ của tuần trước,
    còn thiếu nữa thì nội suy. Các ngày có nhiều ô filled nên bỏ khi đánh giá.
    """
    df = read_series(scn.dataset, [sid]) if df is None else df[df["series_id"] == sid]
    s = df.set_index("t")["load"].sort_index()
    if split:
        a, b = scn.split[split]
        s = s.reindex(pd.date_range(a, b, freq=f"{scn.step_s}s", inclusive="left", tz="UTC"))
    filled = s.isna()
    out = s.interpolate(limit=MAX_INTERP_STEPS, limit_area="inside")
    week = int(7 * 86400 // scn.step_s)
    out = out.fillna(s.shift(week))
    out = out.interpolate(limit_direction="both")
    return pd.DataFrame({"load": out.fillna(0.0).clip(lower=0), "filled": filled.to_numpy()})


def instance_bounds(scn: Scenario, train_load: pd.Series) -> tuple[int, int]:
    """c_min và c_max của một institution: c_max = 1,5 x số instance cần ở đỉnh train set (P99, utilization rho_SLA)."""
    p99 = float(np.nanpercentile(train_load.to_numpy(float), 99)) if len(train_load) else 0.0
    c_peak = max(1, math.ceil(p99 / (scn.profile.capacity * scn.profile.rho_sla)))
    return scn.c_min, max(scn.c_min + 1, math.ceil(scn.c_max_factor * c_peak))


def lead_steps(scn: Scenario) -> int:
    """Số bước phải đặt trước để instance mới kịp sẵn sàng (theo p90 của startup time)."""
    return int(math.ceil(scn.profile.startup.p90_s / scn.step_s)) if scn.profile.startup.p90_s > 0 else 0
