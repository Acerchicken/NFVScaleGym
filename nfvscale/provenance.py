"""Bảng provenance tham số của một scenario (mục 3 của kế hoạch): mỗi con số lấy từ đâu, đo thật hay giả định.

Lệnh: python -m nfvscale provenance --scenario A_fw_cesnet
In ra màn hình và ghi results/provenance/<scenario>.md để dán vào chương phương pháp của luận văn.
"""
from __future__ import annotations

import json
from pathlib import Path

from nfvscale.paths import processed_dir, results_root
from nfvscale.profiles import KINDS, LN20, VNFProfile
from nfvscale.scenario import Scenario


def vn(x: float, d: int = 0) -> str:
    """Định dạng số kiểu Việt Nam: 13.000 và 0,846."""
    s = f"{x:,.{d}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def startup_text(p: VNFProfile) -> str:
    s = p.startup
    if s.dist == "fixed" or s.sigma == 0:
        return f"{vn(s.median_s)} s (cố định)"
    return f"trung vị {vn(s.median_s)} s, p90 {vn(s.p90_s)} s (log-chuẩn)"


def sla_text(p: VNFProfile) -> str:
    if p.sla_kind == "utilization":
        return f"CPU ≤ {vn(p.sla_util_max * 100)} %; bỏ ≤ {vn(p.max_drop * 100, 1)} %"
    return f"p95 ≤ {vn(p.sla_p95_ms, 1)} ms; packet loss ≤ {vn(p.max_drop * 100, 1)} %"


def rho_sla_text(p: VNFProfile) -> str:
    if p.sla_kind == "utilization":
        return f"{vn(p.rho_sla, 2)} (bằng ngưỡng CPU)"
    return (f"{vn(p.rho_sla, 3)} = 1 − ln(20) ÷ (μ × (D − trễ cơ bản)) = 1 − {vn(LN20, 3)} ÷ "
            f"({vn(p.capacity)} × {vn((p.sla_p95_ms - p.base_latency_ms) / 1000, 5)})")


def _row(param: str, value: str, source: str, kind: str) -> dict:
    return {"param": param, "value": value, "source": source, "kind": kind, "kind_vn": KINDS.get(kind, kind)}


def rows(scn: Scenario, bounds: dict[str, tuple[int, int]] | None = None) -> list[dict]:
    from nfvscale.data import get_adapter

    p = scn.profile
    ad = get_adapter(scn.dataset)
    meta_path = processed_dir(scn.dataset) / "meta.json"
    load_def = ad.load_definition
    if meta_path.exists():
        load_def = json.loads(meta_path.read_text(encoding="utf-8")).get("load_definition", load_def)
    u = p.load_unit
    out = [
        _row("Bước thời gian Δ", f"{vn(scn.step_s)} s", f"bằng độ phân giải của {ad.title}", "convention"),
        _row("Tải λ(t)", f"{load_def} ({u}) của từng institution", f"{ad.title}; {ad.source}", "measured"),
        _row("Institution dùng", f"{len(scn.train_series)} để train, {len(scn.unseen_series)} chưa thấy (RQ4)",
             f"lệnh explore với profile {p.name}: đỉnh cần {p.min_instances}–{p.max_instances} instance, "
             "thiếu ≤ 5 %", "convention"),
    ]
    cap = p.param("capacity")
    out.append(_row("Năng lực μ", f"{vn(p.capacity)} {u} mỗi instance", cap.source, cap.kind))
    if p.sla_kind == "latency":
        d = p.param("sla.latency_p95_ms")
        out.append(_row("Ngưỡng SLA D", f"p95 ≤ {vn(p.sla_p95_ms, 1)} ms", d.source, d.kind))
        b = p.param("base_latency_ms")
        out.append(_row("Trễ cơ bản", f"{vn(p.base_latency_ms, 2)} ms", b.source, b.kind))
    else:
        d = p.param("sla.util_max")
        out.append(_row("Ngưỡng SLA (CPU)", f"utilization ≤ {vn(p.sla_util_max * 100)} %", d.source, d.kind))
    md = p.param("sla.max_drop")
    out.append(_row("Packet loss tối đa", f"{vn(p.max_drop * 100, 1)} % mỗi phút", md.source, md.kind or "assumed"))
    out.append(_row("Utilization tối đa ρ_SLA", rho_sla_text(p), "CT5, tính từ các hàng trên", "derived"))
    src = scn.intrastep.get("source")
    if src:
        amp = scn.intrastep.get("amplify", 1.0)
        try:
            title = get_adapter(src).title
        except Exception:  # noqa: BLE001
            title = src
        have = (processed_dir(src) / "series.parquet").exists()
        out.append(_row("Intra-step fluctuation", f"khung {scn.step_s // 60} phút bốc từ {title}, phóng đại × {vn(amp, 1)}"
                        + ("" if have else " (CHƯA prepare, đang dùng g = 1)"),
                        f"{title}, mạng khác cấp (cả mạng CESNET2 thay vì một institution)", "measured"))
    else:
        out.append(_row("Intra-step fluctuation", "không dùng (g = 1)", "", "convention"))
    out.append(_row("Khởi động d", startup_text(p), p.startup.source, p.startup.kind))
    dr = p.param("drain_s")
    out.append(_row("Thời gian rút", f"{vn(p.drain_s)} s vẫn tính tiền sau khi bớt", dr.source, dr.kind))
    pr = p.param("price_usd_per_hour")
    out.append(_row("Giá một instance", f"{vn(p.price_per_hour, 4)} USD/giờ", pr.source, pr.kind))
    cmax = f"{scn.c_min} và {vn(scn.c_max_factor, 1)} × số instance cần ở đỉnh (P99) train set"
    if bounds:
        hi = sorted(b[1] for b in bounds.values())
        cmax += f"; c_max từ {hi[0]} đến {hi[-1]} tùy institution"
    out.append(_row("c_min, c_max", cmax, "tính từ chuỗi tải với μ và ρ_SLA ở trên", "convention"))
    sp = "; ".join(f"{k} {a:%d/%m/%Y}–{b:%d/%m/%Y}" for k, (a, b) in scn.split.items())
    out.append(_row("Chia dữ liệu", sp + " (mốc cuối không tính)", "chia theo thời gian, không xáo trộn", "convention"))
    return out


def to_markdown(scn: Scenario, rs: list[dict]) -> str:
    lines = [f"# Bảng provenance tham số: {scn.name}", "",
             f"VNF profile: `{scn.profile.name}`, bộ dữ liệu: `{scn.dataset}`.", "",
             "| Tham số | Giá trị | Lấy từ đâu | Loại |", "|---|---|---|---|"]
    for r in rs:
        lines.append(f"| {r['param']} | {r['value']} | {r['source'].replace('|', '/')} | {r['kind_vn']} |")
    lines += ["", "Loại: " + "; ".join(f"{v} ({k})" for k, v in KINDS.items()) + ".",
              "Mọi hàng 'giả định' có thí nghiệm độ nhạy đi kèm."]
    return "\n".join(lines) + "\n"


def write(scn: Scenario, rs: list[dict]) -> Path:
    out = results_root() / "provenance" / f"{scn.name}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(to_markdown(scn, rs), encoding="utf-8")
    return out
