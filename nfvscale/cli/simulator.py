"""Nhóm lệnh VNF profile và simulator: profiles, provenance, check-sim."""
from __future__ import annotations

import pandas as pd


def cmd_profiles(args) -> int:
    from nfvscale.profiles import KINDS, available_profiles, load_profile
    from nfvscale.provenance import sla_text, startup_text, vn

    short = {"measured": "Đ", "derived": "S", "cited": "T", "assumed": "G", "convention": "Q"}
    rows = []
    for name in available_profiles():
        p = load_profile(name)
        sla_key = "sla.latency_p95_ms" if p.sla_kind == "latency" else "sla.util_max"
        kinds = "/".join(short.get(k, "?") for k in
                         [p.param("capacity").kind, p.param("price_usd_per_hour").kind, p.startup.kind,
                          p.param(sla_key).kind])
        rows.append({"profile": name, "dạng": p.form, "μ mỗi instance": f"{vn(p.capacity)} {p.load_unit}",
                     "khởi động": startup_text(p).replace(" (log-chuẩn)", ""),
                     "giá USD/giờ": vn(p.price_per_hour, 4), "SLA": sla_text(p), "ρ_SLA": vn(p.rho_sla, 3),
                     "loại μ/giá/khởi động/SLA": kinds})
    with pd.option_context("display.width", 250, "display.max_colwidth", 60):
        print(pd.DataFrame(rows).to_string(index=False))
    print("\nLoại: " + ", ".join(f"{short[k]} = {v}" for k, v in KINDS.items()))
    print("ρ_SLA: utilization tối đa mỗi instance mà vẫn giữ SLA (CT5). Nguồn từng số: python -m nfvscale provenance")
    return 0


def _scenario_bounds(scn) -> dict:
    from nfvscale.scenario import instance_bounds, read_series, series_load
    try:
        df = read_series(scn.dataset, scn.all_series)
    except FileNotFoundError:
        return {}
    return {sid: instance_bounds(scn, series_load(scn, sid, "train", df)["load"]) for sid in scn.all_series
            if (df["series_id"] == sid).any()}


def cmd_provenance(args) -> int:
    from nfvscale import provenance as P
    from nfvscale.scenario import load_scenario

    scn = load_scenario(args.scenario)
    rs = P.rows(scn, _scenario_bounds(scn))
    print(f"Bảng provenance tham số: {scn.name} (profile {scn.profile.name}, dữ liệu {scn.dataset})\n")
    for r in rs:
        print(f"{r['param']:<22} {r['value']}  [{r['kind_vn']}]")
        if r["source"]:
            print(f"{'':<22} nguồn: {r['source']}")
    out = P.write(scn, rs)
    n_assumed = sum(r["kind"] == "assumed" for r in rs)
    print(f"\n{len(rs)} hàng, {n_assumed} hàng là giả định (sẽ quét độ nhạy). Bản Markdown: {out}")
    return 0


def cmd_check_sim(args) -> int:
    from nfvscale.scenario import load_scenario
    from nfvscale.sim import check as C

    scn = load_scenario(args.scenario)
    p = scn.profile
    print(f"Scenario {scn.name}: profile {p.name}, μ = {p.capacity:,.0f} {p.load_unit}, ρ_SLA = {p.rho_sla:.3f}")
    rep = C.run(scn, n_steps=args.steps, seed=args.seed)
    print(f"Intra-step fluctuation: {rep['intrastep']} ({rep['intrastep_windows']:,} khung)\n")

    print("1) Ví dụ số trong kế hoạch (mục 5)")
    for e in rep["examples"]:
        print(f"   {'OK ' if e['ok'] else 'SAI'} {e['check']:<42} kế hoạch {e['plan']:<8} code {e['code']} {e['unit']}")

    print("\n2) Mô phỏng từng gói trên một instance, utilization cố định (lệch phải < 10 %)")
    print("   utilization   p95 công thức   p95 từng gói   lệch    p95 nếu xử lý cố định (M/D/1)")
    for g in rep["grid"]:
        print(f"   {g['rho']:<8.3f}  {g['p95_formula_ms']:>9.3f} ms    {g['p95_packet_ms']:>9.3f} ms  "
              f"{g['err']:>6.1%}   {g['p95_md1_ms']:.3f} ms")

    print("\n3) Bước 10 phút thật, số instance theo CT2 với ρ_SLA, tải dao động từng phút")
    real = rep["real"]
    if "skipped" in real:
        print(f"   BỎ QUA: {real['skipped']}")
    else:
        print(f"   {real['steps_used']} bước ({real['minutes']} phút); bỏ {real['steps_skipped_rho_ge_0.97']} bước có phút "
              f"bận >= 97 %. Phút lệch < 10 %: {real['share_err_below_10pct']:.1%} (cần >= 95 %). "
              f"Lệch trung vị {real['median_err']:.1%}, lệch p95 {real['p95_err']:.1%}")

    print("\n4) Simulator")
    for e in rep["engine"]:
        print(f"   {'OK ' if e['ok'] else 'SAI'} {e['check']:<42} {e['value']}")
    print(f"\nChi tiết: {rep['out_dir']}")
    print("KẾT LUẬN:", "ĐẠT" if rep["passed"] else "CHƯA ĐẠT (xem dòng SAI hoặc lệch >= 10 % ở trên)")
    return 0 if rep["passed"] else 1


def register(sub) -> None:
    sub.add_parser("profiles", help="bảng các VNF profile: năng lực, khởi động, giá, SLA").set_defaults(func=cmd_profiles)

    pv = sub.add_parser("provenance", help="bảng provenance tham số của một scenario")
    pv.add_argument("--scenario", required=True, help="tên file trong configs/scenarios, ví dụ A_fw_cesnet")
    pv.set_defaults(func=cmd_provenance)

    cs = sub.add_parser("check-sim", help="kiểm chứng simulator: công thức, mô phỏng từng gói, bảo toàn tải")
    cs.add_argument("--scenario", required=True)
    cs.add_argument("--steps", type=int, default=20, help="số bước 10 phút thật đem mô phỏng từng gói")
    cs.add_argument("--seed", type=int, default=0)
    cs.set_defaults(func=cmd_check_sim)
