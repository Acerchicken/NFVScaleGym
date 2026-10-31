"""Dòng lệnh: python -m nfvscale <lệnh> ...  (gõ python -m nfvscale -h để xem tất cả)."""
from __future__ import annotations

import argparse
import platform
import sys
from importlib import metadata

import pandas as pd

from nfvscale import __version__
from nfvscale.paths import REPO_ROOT, data_root, processed_dir, results_root


def _ver(pkg: str) -> str:
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return "CHƯA CÀI"


def cmd_info(args) -> int:
    from nfvscale.data import dataset_keys
    from nfvscale.profiles import available_profiles

    print(f"nfvscale {__version__}  |  Python {platform.python_version()} ({sys.executable})")
    print(f"Repo:      {REPO_ROOT}")
    print(f"Dữ liệu:   {data_root()}  ({'đã có' if data_root().exists() else 'chưa có, sẽ tự tạo'})")
    print(f"Kết quả:   {results_root()}")
    for pkg in ["numpy", "pandas", "pyarrow", "tables", "cesnet-tszoo", "matplotlib", "pyyaml"]:
        print(f"  {pkg:<13} {_ver(pkg)}")
    print(f"Bộ dữ liệu: {', '.join(dataset_keys())}")
    print(f"Hồ sơ VNF:  {', '.join(available_profiles())}")
    for key in dataset_keys():
        p = processed_dir(key) / "series.parquet"
        print(f"  {key:<13} {'đã prepare' if p.exists() else 'chưa prepare'}")
    return 0


def _adapter(args):
    from nfvscale.data import get_adapter
    kw = {}
    if getattr(args, "subset", None):
        kw["subset"] = args.subset
    return get_adapter(args.dataset, **kw)


def cmd_download(args) -> int:
    import time

    from nfvscale.data import tszoo

    ad = _adapter(args)
    db_cls, name = ad.tszoo_target()
    print(f"Tải {ad.title} ({ad.size_hint}) vào {data_root()} ...")
    for attempt in range(1, args.retries + 1):
        try:
            path = ad.download(download_source=args.source)
        except RuntimeError as e:
            got = tszoo.partial_bytes(db_cls, name) / 1e6
            print(f"\n[lần {attempt}/{args.retries}] chưa xong, đã có {got:,.1f} MB trên đĩa. Lỗi: {str(e).splitlines()[1:2]}")
            if attempt == args.retries:
                print("Hết số lần thử. Chạy lại đúng lệnh này để tải tiếp (phần đã tải được giữ lại),")
                print(f"hoặc tải tay: python -m nfvscale urls {args.dataset}")
                return 1
            print(f"Thử lại sau {args.wait} giây (tải tiếp từ chỗ dừng)...")
            time.sleep(args.wait)
            continue
        print(f"Xong: {path}  ({path.stat().st_size / 1e6:,.1f} MB)")
        return 0
    return 1


def cmd_urls(args) -> int:
    from nfvscale.data import tszoo

    db_cls, name = _adapter(args).tszoo_target()
    print(f"File cần có: {tszoo.expected_path(db_cls, name)}")
    print(f"SHA-256:     {tszoo.expected_sha256(db_cls, name) or '(thư viện không ghi)'}\n")
    for i, urls in enumerate(tszoo.source_urls(db_cls, name), 1):
        kind = "1 file" if len(urls) == 1 else f"{len(urls)} mảnh, tải đủ rồi ghép theo thứ tự"
        print(f"Nguồn {i} ({kind}):")
        for u in urls:
            print(f"  {u}")
    print("\nTải xong (bằng trình duyệt hoặc IDM) thì chạy, liệt kê các mảnh đúng thứ tự:")
    print(f"  python -m nfvscale import-file {args.dataset} <file1> [<file2> ...]")
    return 0


def cmd_import_file(args) -> int:
    from pathlib import Path

    from nfvscale.data import tszoo

    db_cls, name = _adapter(args).tszoo_target()
    print(f"Ghép {len(args.files)} file và kiểm SHA-256 (mất vài phút với file 800 MB)...")
    path = tszoo.import_files(db_cls, name, [Path(f) for f in args.files])
    print(f"Xong: {path}  ({path.stat().st_size / 1e6:,.1f} MB). Giờ chạy được: python -m nfvscale prepare {args.dataset}")
    return 0


def cmd_prepare(args) -> int:
    ad = _adapter(args)
    out = ad.prepare(limit_series=args.limit_series)
    from nfvscale.data import load_processed
    df, meta = load_processed(ad.key)
    print(f"Đã ghi {out}")
    print(f"  {meta['n_series']} chuỗi, {meta['n_rows']:,} dòng, {meta['t_start']} -> {meta['t_end']}")
    print(f"  tải chính: {meta['load_definition']} ({meta['load_unit']}), ô thiếu {meta['missing_fraction']:.2%}")
    if "packet_rate" in df.columns:
        r = (df["packet_rate"] / df["load"]).replace([float("inf")], pd.NA).dropna().median()
        print(f"  đối chiếu: trung vị packet_rate / load = {r:.3f} (gần 1 nghĩa là packet_rate đã là gói/giây)")
    return 0


def cmd_validate(args) -> int:
    from nfvscale.data import load_processed
    from nfvscale.data import validate as V

    df, meta = load_processed(args.dataset, columns=["series_id", "t", "load"])
    rep, s = V.run(args.dataset, df, meta)
    print(f"{args.dataset}: {s['n_series']} chuỗi  |  OK {s['OK']}  WARN {s['WARN']}  ERROR {s['ERROR']}"
          f"  |  ô thiếu toàn bộ {s['missing_fraction_overall']:.2%}")
    bad = rep[rep["level"] != "OK"].sort_values(["level", "missing_frac"], ascending=[True, False])
    if len(bad):
        with pd.option_context("display.width", 200, "display.max_colwidth", 80):
            print(bad[["series_id", "level", "notes"]].head(args.show).to_string(index=False))
        if len(bad) > args.show:
            print(f"... còn {len(bad) - args.show} chuỗi nữa, xem {processed_dir(args.dataset) / 'validate_report.csv'}")
    print("KẾT LUẬN:", "ĐẠT (không có ERROR)" if s["passed"] else "CHƯA ĐẠT (có ERROR, xem bảng trên)")
    return 0 if s["passed"] else 1


def cmd_explore(args) -> int:
    from nfvscale.data import load_processed
    from nfvscale.data import explore as X
    from nfvscale.profiles import load_profile

    prof = load_profile(args.vnf)
    if args.rho:
        from dataclasses import replace
        prof = replace(prof, rho_target=args.rho)
    df, meta = load_processed(args.dataset, columns=["series_id", "t", "load"])
    if meta["load_unit"] != prof.load_unit:
        print(f"CHÚ Ý: dữ liệu tính bằng '{meta['load_unit']}' còn hồ sơ tính bằng '{prof.load_unit}'.")
    summ, report = X.run(args.dataset, df, meta, prof)
    n_ok = int(summ["eligible"].sum())
    cols = ["series_id", "mean", "p99", "p99_over_mean", "c_mean", "c_peak", "daily_acf", "missing_frac"]
    ok = summ[summ["eligible"]].sort_values("c_peak")
    if len(ok):
        print(ok[[c for c in cols if c in ok]].to_string(index=False, max_rows=args.show))
    print(f"\n{n_ok} / {len(summ)} chuỗi đạt (c_peak trong {prof.min_instances}-{prof.max_instances} máy, "
          f"thiếu <= 5 %, không ERROR).")
    print(f"Báo cáo: {report}")
    return 0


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
        rows.append({"hồ sơ": name, "dạng": p.form, "μ mỗi instance": f"{vn(p.capacity)} {p.load_unit}",
                     "khởi động": startup_text(p).replace(" (log-chuẩn)", ""),
                     "giá USD/giờ": vn(p.price_per_hour, 4), "SLA": sla_text(p), "ρ_SLA": vn(p.rho_sla, 3),
                     "loại μ/giá/khởi động/SLA": kinds})
    with pd.option_context("display.width", 250, "display.max_colwidth", 60):
        print(pd.DataFrame(rows).to_string(index=False))
    print("\nLoại: " + ", ".join(f"{short[k]} = {v}" for k, v in KINDS.items()))
    print("ρ_SLA: mức bận tối đa mỗi instance mà vẫn giữ SLA (CT5). Nguồn từng số: python -m nfvscale provenance")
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
    print(f"Bảng nguồn gốc tham số: {scn.name} (hồ sơ {scn.profile.name}, dữ liệu {scn.dataset})\n")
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
    print(f"Kịch bản {scn.name}: hồ sơ {p.name}, μ = {p.capacity:,.0f} {p.load_unit}, ρ_SLA = {p.rho_sla:.3f}")
    rep = C.run(scn, n_steps=args.steps, seed=args.seed)
    print(f"Dao động trong bước: {rep['intrastep']} ({rep['intrastep_windows']:,} khung)\n")

    print("1) Ví dụ số trong kế hoạch (mục 5)")
    for e in rep["examples"]:
        print(f"   {'OK ' if e['ok'] else 'SAI'} {e['check']:<42} kế hoạch {e['plan']:<8} code {e['code']} {e['unit']}")

    print("\n2) Mô phỏng từng gói trên một instance, mức bận cố định (lệch phải < 10 %)")
    print("   mức bận   p95 công thức   p95 từng gói   lệch    p95 nếu xử lý cố định (M/D/1)")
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


def build_parser() -> argparse.ArgumentParser:
    from nfvscale.data import dataset_keys

    p = argparse.ArgumentParser(prog="python -m nfvscale", description="NFVScaleGym")
    p.add_argument("--version", action="version", version=f"nfvscale {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("info", help="in phiên bản, đường dẫn, thư viện đã cài").set_defaults(func=cmd_info)

    d = sub.add_parser("download", help="tải dữ liệu gốc về thư mục Data")
    d.add_argument("dataset", choices=dataset_keys())
    d.add_argument("--subset", help="chỉ cho vigo_kpi: sessions | downstream | internet | vpn")
    d.add_argument("--source", default="auto", choices=["auto", "datazoo", "google_drive", "zenodo"],
                   help="nguồn tải (auto = thử lần lượt)")
    d.add_argument("--retries", type=int, default=30, help="số lần thử lại khi mạng đứt (mỗi lần tải tiếp từ chỗ dừng)")
    d.add_argument("--wait", type=int, default=10, help="số giây chờ giữa hai lần thử")
    d.set_defaults(func=cmd_download)

    u = sub.add_parser("urls", help="in đường dẫn tải và SHA-256 để tải tay bằng trình duyệt hoặc IDM")
    u.add_argument("dataset", choices=dataset_keys())
    u.add_argument("--subset")
    u.set_defaults(func=cmd_urls)

    im = sub.add_parser("import-file", help="đưa file tải tay vào đúng chỗ (ghép mảnh, kiểm SHA-256)")
    im.add_argument("dataset", choices=dataset_keys())
    im.add_argument("files", nargs="+", help="các file đã tải, đúng thứ tự .001 .002 ...")
    im.add_argument("--subset")
    im.set_defaults(func=cmd_import_file)

    pr = sub.add_parser("prepare", help="đưa dữ liệu gốc về bảng chuẩn Data/processed/<bộ>/series.parquet")
    pr.add_argument("dataset", choices=dataset_keys())
    pr.add_argument("--subset")
    pr.add_argument("--limit-series", type=int, help="chỉ lấy N chuỗi đầu (để thử nhanh)")
    pr.set_defaults(func=cmd_prepare)

    v = sub.add_parser("validate", help="kiểm tra chất lượng bảng chuẩn")
    v.add_argument("dataset", help="tên thư mục trong Data/processed, ví dụ cesnet_ts24")
    v.add_argument("--show", type=int, default=25, help="số dòng cảnh báo in ra")
    v.set_defaults(func=cmd_validate)

    x = sub.add_parser("explore", help="mỗi chuỗi cần bao nhiêu máy theo một hồ sơ VNF")
    x.add_argument("dataset")
    x.add_argument("--vnf", default="fw_t2micro", help="tên hồ sơ trong nfvscale/profiles")
    x.add_argument("--rho", type=float, help="ghi đè rho_target của hồ sơ")
    x.add_argument("--show", type=int, default=60)
    x.set_defaults(func=cmd_explore)

    sub.add_parser("profiles", help="bảng các hồ sơ VNF: năng lực, khởi động, giá, SLA").set_defaults(func=cmd_profiles)

    pv = sub.add_parser("provenance", help="bảng nguồn gốc tham số của một kịch bản")
    pv.add_argument("--scenario", required=True, help="tên file trong configs/scenarios, ví dụ A_fw_cesnet")
    pv.set_defaults(func=cmd_provenance)

    cs = sub.add_parser("check-sim", help="kiểm chứng simulator: công thức, mô phỏng từng gói, bảo toàn tải")
    cs.add_argument("--scenario", required=True)
    cs.add_argument("--steps", type=int, default=20, help="số bước 10 phút thật đem mô phỏng từng gói")
    cs.add_argument("--seed", type=int, default=0)
    cs.set_defaults(func=cmd_check_sim)
    return p


def main(argv: list[str] | None = None) -> int:
    # Tiếng Việt vẫn in được khi chuyển hướng ra file trên Windows (bảng mã mặc định không phải UTF-8)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    # cảnh báo của code in gọn một dòng, không kèm đường dẫn file
    import warnings
    warnings.formatwarning = lambda msg, *a, **k: f"CHÚ Ý: {msg}\n"
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)
