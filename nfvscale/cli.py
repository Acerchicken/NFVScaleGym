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
    for pkg in ["numpy", "pandas", "pyarrow", "tables", "cesnet-tszoo", "matplotlib", "pyyaml", "gymnasium", "scipy",
                "torch", "lightning", "pytorch-forecasting", "timesfm", "stable-baselines3", "tensorboard"]:
        print(f"  {pkg:<13} {_ver(pkg)}")
    print(f"Bộ dữ liệu: {', '.join(dataset_keys())}")
    print(f"VNF profile:  {', '.join(available_profiles())}")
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
        print(f"CHÚ Ý: dữ liệu tính bằng '{meta['load_unit']}' còn profile tính bằng '{prof.load_unit}'.")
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


def parse_overrides(items: list[str] | None) -> dict:
    """['startup_s=300', 'mu_scale=0.8'] -> {'startup_s': 300.0, 'mu_scale': 0.8}"""
    out = {}
    for it in items or []:
        k, sep, v = it.partition("=")
        if not sep:
            raise SystemExit(f"--set cần dạng tên=giá_trị, ví dụ startup_s=300 (nhận được '{it}')")
        out[k.strip()] = float(v)
    return out


def cmd_evaluate(args) -> int:
    from nfvscale.eval.run import evaluate
    from nfvscale.scenario import load_scenario, with_overrides

    scn = load_scenario(args.scenario)
    if args.set:
        scn = with_overrides(scn, **parse_overrides(args.set))
        print(f"Ghi đè: {scn.overrides}")
    out = evaluate(scn, args.policies, args.split, list(range(args.seeds)), args.series, args.max_days, args.out)
    print(f"Xong. Kết quả: {out}")
    print(f"Tiếp theo: python -m nfvscale compare {out}")
    return 0


def cmd_compare(args) -> int:
    from nfvscale.eval.compare import METRICS, compare

    rep = compare(args.run, args.ref)
    m, s, meta = rep["mean"], rep["sd"], rep["meta"]
    print(f"{meta['scenario']} / tập {meta['split']} / nhóm {meta['series_group']}: "
          f"{rep['n_episodes']} ngày x {len(meta['seeds'])} seed\n")
    pct = {"violation_rate", "drop_rate", "over_prov", "under_prov"}
    cols = ["violation_rate", "drop_rate", "inst_hours", "scale_actions", "over_prov", "under_prov", "p95_ms_median"]
    rows = []
    for p in m.index:
        row = {"policy": p}
        for c in cols:
            v, e = m.loc[p, c], s.loc[p, c]
            row[METRICS[c]] = f"{100 * v:.2f} ± {100 * e:.2f} %" if c in pct else f"{v:.2f} ± {e:.2f}"
        if "gap_to_oracle" in m:
            row["đắt hơn oracle"] = f"{100 * m.loc[p, 'gap_to_oracle']:+.0f} %"
        rows.append(row)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(pd.DataFrame(rows).to_string(index=False))
    pt = rep["paired"]
    if len(pt):
        print(f"\nSo từng ngày với {rep['ref']} (cùng institution, cùng ngày; p < 0,05: khác thật):")
        for _, r in pt.iterrows():
            pct_metric = "vi phạm" in r["chỉ số"]
            val, unit = (100 * r["chênh"], "điểm %") if pct_metric else (r["chênh"], "instance-hours")
            sig = "khác thật" if r["p"] < 0.05 else "chưa thấy khác rõ"
            print(f"  {r['so sánh']:<24} {r['chỉ số']:<18} chênh {val:+8.2f} {unit:<12} "
                  f"tốt hơn ở {r['tốt hơn']:4.0%} số ngày, kém hơn ở {r['kém hơn']:4.0%}   p = {r['p']:.2g} ({sig})")
    if len(rep["meta"]["seeds"]) > 1 and rep["seed_sd_max"] < 0.001:
        print("  Các seed cho kết quả gần như trùng nhau, nên ở đây so theo từng ngày thay vì kiểm định Welch qua seed.\n"
              "  Welch dành cho PPO ở bước 6, khi mỗi seed là một lần train riêng (bảng Welch vẫn ghi ở welch.csv).")
    print("\nKiểm tra thứ tự hợp lý (điều kiện đạt của bước 4):")
    for c in rep["checks"]:
        print(f"  {'OK ' if c['ok'] else 'SAI'} {c['check']}")
    print(f"\nHình Pareto: {rep['pareto']}")
    ok = all(c["ok"] for c in rep["checks"])
    print("KẾT LUẬN:", "ĐẠT" if ok else "CHƯA ĐẠT (xem dòng SAI)")
    return 0 if ok else 1


def cmd_plot_day(args) -> int:
    from nfvscale.eval.plot_day import plot_day

    print(f"Đã vẽ: {plot_day(args.run, args.day, args.series)}")
    return 0


def cmd_forecast_train(args) -> int:
    from nfvscale.forecast.neural_common import train
    from nfvscale.scenario import load_scenario

    scn = load_scenario(args.scenario)
    out = train(scn, args.model, H=args.horizon, quick=args.quick, max_epochs=args.epochs,
                batches_per_epoch=args.batches, max_series=args.max_series, batch_size=args.batch_size)
    import json
    info = json.loads((out / "train_info.json").read_text(encoding="utf-8"))
    print(f"Xong: {info['epochs_run']} epoch, {info['train_seconds']} giây ({info['seconds_per_epoch']} giây/epoch), "
          f"val_loss tốt nhất {info['best_val_loss']:.4f}")
    print(f"Model lưu ở: {out}")
    print(f"Tiếp theo: python -m nfvscale forecast-bench --scenario {scn.name} --models season_week {args.model}")
    return 0


def cmd_forecast_bench(args) -> int:
    from nfvscale.forecast.bench import bench, checks
    from nfvscale.forecast.runtime import forecast_dir
    from nfvscale.scenario import load_scenario

    scn = load_scenario(args.scenario)
    res = bench(scn, args.models, args.split, args.series, args.horizon, args.use_cache, args.every, args.context)
    H = [c for c in res.columns if c.startswith("MAE_h") and c != "MAE_h1"]
    show = res.copy()
    for c in ["MAE", "MAE_h1", *H, "pinball90", "width"]:
        show[c] = show[c].map(lambda v: f"{v:.3f}")
    for c in ["cov90", "cov10", "MAE_rel"]:
        show[c] = show[c].map(lambda v: f"{v:.1%}")
    show["n"] = show["n"].map(lambda v: f"{v:,}")
    p = scn.profile
    print(f"\n{scn.name} / tập {args.split}: MAE, pinball90, width tính theo số instance (1 instance = "
          f"{p.capacity * p.rho_sla:,.0f} pps); MAE_rel là sai số so với tải điển hình của institution")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(show.to_string(index=False))
    ck = checks(res)
    if ck:
        print("\nĐiều kiện đạt của bước 5:")
        for ok, msg in ck:
            print(f"  {'   ' if ok is None else 'OK ' if ok else 'SAI'} {msg}")
    print(f"\nBảng điểm: {forecast_dir(scn) / f'bench_{args.split}.csv'}")
    print(f"Cache dự báo (cho fcast:<model> và PPO): {forecast_dir(scn)}/<model>/pred_{args.split}.parquet")
    bad = [c for c in ck if c[0] is False]
    if ck and any(c[0] is not None for c in ck):
        print("KẾT LUẬN:", "ĐẠT" if not bad else "CHƯA ĐẠT (xem dòng SAI)")
    return 0 if not bad else 1


def cmd_forecast_explain(args) -> int:
    from nfvscale.forecast.explain import CAL_MIN, explain
    from nfvscale.forecast.registry import is_tft
    from nfvscale.scenario import load_scenario

    scn = load_scenario(args.scenario)
    if not is_tft(args.model):
        print("Chỉ TFT có weight chọn biến và attention để đọc; LSTM không có.")
        return 2
    rep = explain(scn, args.windows, args.model)
    print(f"{args.model}, trên {rep['n_windows']:,} window ngẫu nhiên của val set:")
    for part, name in (("static", "Static feature"), ("encoder", "Nhìn lại 144 bước"), ("decoder", "H bước tới")):
        items = ", ".join(f"{k} {v:.0%}" for k, v in rep[part].items())
        print(f"  {name:<18} {items}")
    cal = rep["calendar_weight"]
    print(f"  Tổng weight của calendar feature: nhìn lại {cal['encoder']:.0%}, bước tới {cal['decoder']:.0%}")
    print(f"  Attention lớn nhất ở lag {rep['attention_top_lag']} bước "
          f"({rep['attention_top_lag'] * scn.step_s / 3600:.1f} giờ trước)")
    if rep["passed"] is not None:
        print(f"\n  {'OK ' if rep['passed'] else 'SAI'} calendar feature có weight khác 0 (ít nhất {CAL_MIN:.0%})")
    print(f"Hình: {rep['png']}\nSố liệu: {rep['dir']}")
    return 0 if rep["passed"] is not False else 1


def cmd_train(args) -> int:
    from nfvscale.env.observation import RewardWeights
    from nfvscale.rl.spec import RLSpec
    from nfvscale.rl.train import TrainConfig, summarize, train
    from nfvscale.scenario import load_scenario

    scn = load_scenario(args.scenario)
    spec = RLSpec.parse(args.spec or f"{args.algo}:{args.obs}" + (f"@{args.tag}" if args.tag else ""))
    if not args.report:
        w = RewardWeights(**{k: v for k, v in (("w_v", args.w_v), ("w_c", args.w_c), ("c_ref", args.c_ref))
                             if v is not None})
        cfg = TrainConfig.make(args.quick, timesteps=args.timesteps, eval_every=args.eval_every,
                               val_days=args.val_days, horizon=args.horizon, calendar=not args.no_calendar,
                               action=args.action, weights=w, memory=args.memory or None,
                               stabilize=args.stabilize)
        print(f"Train {spec} trên {scn.name}, seed {args.seeds}, {cfg.timesteps:,} bước mỗi seed, "
              f"{args.jobs} tiến trình song song")
        rep = train(scn, spec, args.seeds, cfg, jobs=args.jobs)
    else:
        rep = summarize(scn, spec)
    print_train_summary(rep)
    bad = [c for c in rep["checks"] if not c[0]]
    return 0 if not bad else 1


def print_train_summary(rep: dict) -> None:
    rows = rep["rows"].copy()
    rows["violation"] = rows["violation"].map(lambda v: f"{v:.2%}")
    rows[["inst_hours", "reward"]] = rows[["inst_hours", "reward"]].round(2)
    rows["converged"] = rows["converged"].map({True: "có", False: "chưa"})
    print(f"\n{rep['spec']}: checkpoint tốt nhất của từng seed trên val")
    with pd.option_context("display.width", 200):
        print(rows.to_string(index=False))
    ref = rep["reference"]
    if ref:
        for name in ("threshold", "hpa"):
            r = ref[name]
            print(f"  {name:<9} trên cùng {ref['val_days']} ngày val: V {r['violation']:.2%}, "
                  f"{r['inst_hours']:.2f} instance-hours, reward {r['reward']:.2f}")
    print("\nĐiều kiện đạt của bước 6:")
    for ok, msg in rep["checks"]:
        print(f"  {'OK ' if ok else 'SAI'} {msg}")
    print(f"Model: {rep['dir']}/seed<k>/model_best.zip")
    print(f"Đồ thị: tensorboard --logdir {rep['dir']}")
    print("KẾT LUẬN:", "ĐẠT" if all(c[0] for c in rep["checks"]) else "CHƯA ĐẠT (xem dòng SAI)")


def cmd_run_exp(args) -> int:
    from nfvscale.exp.runner import experiment_names, run_experiment

    if not args.experiments:
        print("Các thí nghiệm có sẵn (configs/experiments):", ", ".join(experiment_names()))
        return 0
    for name in args.experiments:
        out = run_experiment(name, quick=args.quick, force=args.force, jobs=args.jobs, only=args.only)
        print(f"\nXong {name}. Kết quả: {out}")
    print(f"Tiếp theo: python -m nfvscale report{' --quick' if args.quick else ''}")
    return 0


def cmd_report(args) -> int:
    from nfvscale.exp.report import report

    out = report(args.out, quick=args.quick, names=args.experiments)
    print(f"Báo cáo: {out} (mục lục ở README.md)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    from nfvscale.data import dataset_keys

    p = argparse.ArgumentParser(prog="python -m nfvscale", description="NFVScaleGym")
    p.add_argument("--version", action="version", version=f"nfvscale {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("info", help="in phiên bản, đường dẫn, thư viện đã cài").set_defaults(func=cmd_info)

    d = sub.add_parser("download", help="tải raw data về thư mục Data")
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

    pr = sub.add_parser("prepare", help="đưa raw data về bảng chuẩn Data/processed/<bộ>/series.parquet")
    pr.add_argument("dataset", choices=dataset_keys())
    pr.add_argument("--subset")
    pr.add_argument("--limit-series", type=int, help="chỉ lấy N chuỗi đầu (để thử nhanh)")
    pr.set_defaults(func=cmd_prepare)

    v = sub.add_parser("validate", help="kiểm tra chất lượng bảng chuẩn")
    v.add_argument("dataset", help="tên thư mục trong Data/processed, ví dụ cesnet_ts24")
    v.add_argument("--show", type=int, default=25, help="số dòng cảnh báo in ra")
    v.set_defaults(func=cmd_validate)

    x = sub.add_parser("explore", help="mỗi chuỗi cần bao nhiêu máy theo một VNF profile")
    x.add_argument("dataset")
    x.add_argument("--vnf", default="fw_t2micro", help="tên profile trong nfvscale/profiles")
    x.add_argument("--rho", type=float, help="ghi đè rho_target của profile")
    x.add_argument("--show", type=int, default=60)
    x.set_defaults(func=cmd_explore)

    sub.add_parser("profiles", help="bảng các VNF profile: năng lực, khởi động, giá, SLA").set_defaults(func=cmd_profiles)

    pv = sub.add_parser("provenance", help="bảng provenance tham số của một scenario")
    pv.add_argument("--scenario", required=True, help="tên file trong configs/scenarios, ví dụ A_fw_cesnet")
    pv.set_defaults(func=cmd_provenance)

    cs = sub.add_parser("check-sim", help="kiểm chứng simulator: công thức, mô phỏng từng gói, bảo toàn tải")
    cs.add_argument("--scenario", required=True)
    cs.add_argument("--steps", type=int, default=20, help="số bước 10 phút thật đem mô phỏng từng gói")
    cs.add_argument("--seed", type=int, default=0)
    cs.set_defaults(func=cmd_check_sim)

    ev = sub.add_parser("evaluate", help="chạy các policy trên mọi ngày của một tập, nhiều seed")
    ev.add_argument("--scenario", required=True)
    ev.add_argument("--policies", nargs="+", default=["static", "threshold", "hpa", "oracle"],
                    help="static, threshold[:hi,lo], hpa[:rho*], oracle, fcast:<model>[:pXX], "
                         "ppo:base, ppo:fcast:tft_q, dqn, a2c, ppo_lag (policy RL cần train trước)")
    ev.add_argument("--split", default="val", choices=["train", "val", "test"])
    ev.add_argument("--seeds", type=int, default=5, help="số seed (0, 1, ..., N-1)")
    ev.add_argument("--series", default="train", choices=["train", "unseen", "all"],
                    help="nhóm institution: train = 21 institution dùng để train, unseen = 5 institution giữ riêng")
    ev.add_argument("--max-days", type=int, help="chỉ lấy N ngày đầu của mỗi institution (thử nhanh)")
    ev.add_argument("--out", help="thư mục kết quả (mặc định results/<scenario>/<tập>)")
    ev.add_argument("--set", nargs="+", metavar="TÊN=GIÁ_TRỊ",
                    help="ghi đè tham số để thử độ nhạy: startup_s, sla_ms, amplify, mu_scale; ví dụ --set startup_s=300")
    ev.set_defaults(func=cmd_evaluate)

    cp = sub.add_parser("compare", help="bảng so sánh, kiểm định Welch, hình Pareto")
    cp.add_argument("run", help="thư mục kết quả của evaluate, ví dụ results/A_fw_cesnet/val")
    cp.add_argument("--ref", help="policy làm mốc cho kiểm định (mặc định hpa)")
    cp.set_defaults(func=cmd_compare)

    pd_ = sub.add_parser("plot-day", help="vẽ một ngày: số instance của từng policy so với nhu cầu thật")
    pd_.add_argument("--run", required=True)
    pd_.add_argument("--day", required=True, help="ví dụ 2024-05-02")
    pd_.add_argument("--series", help="institution (mặc định: institution tải lớn nhất ngày đó)")
    pd_.set_defaults(func=cmd_plot_day)

    ft = sub.add_parser("forecast-train", help="train forecaster TFT hoặc LSTM quantile")
    ft.add_argument("--scenario", required=True)
    ft.add_argument("--model", required=True, choices=["tft_q", "lstm_q", "tft_q_nocal"],
                    help="tft_q_nocal = TFT không có calendar feature (TN1)")
    ft.add_argument("--quick", action="store_true", help="thử nhanh: 20 institution, 2 epoch x 20 batch (vài chục giây)")
    ft.add_argument("--epochs", type=int, help="số epoch tối đa (mặc định 30; dừng sớm nếu val không tốt lên 4 epoch)")
    ft.add_argument("--batches", type=int, help="số batch mỗi epoch (mặc định 300)")
    ft.add_argument("--batch-size", type=int, default=128)
    ft.add_argument("--max-series", type=int, help="chỉ dùng N institution đầu")
    ft.add_argument("--horizon", type=int, default=6, help="số bước dự báo H (mặc định 6 = 1 giờ)")
    ft.set_defaults(func=cmd_forecast_train)

    fb = sub.add_parser("forecast-bench", help="dự báo trên một tập, lưu cache dự báo, chấm điểm các model")
    fb.add_argument("--scenario", required=True)
    fb.add_argument("--models", nargs="+", default=["naive", "season_day", "season_week", "holt_winters", "lstm_q", "tft_q"],
                    help="thêm timesfm để so foundation model của Google (cần pip install -e \".[foundation]\")")
    fb.add_argument("--split", default="val", choices=["train", "val", "test"])
    fb.add_argument("--series", default="all", choices=["train", "unseen", "all"],
                    help="nhóm institution in trong bảng (cache luôn có mọi institution của scenario)")
    fb.add_argument("--horizon", type=int, default=6, help="H của các bộ đơn giản (bộ nơ-ron dùng H lúc train)")
    fb.add_argument("--use-cache", action="store_true", help="dùng lại cache đã có thay vì dự báo lại")
    fb.add_argument("--every", type=int, default=1,
                    help="chỉ dự báo và chấm cứ N bước một origin (6 = mỗi giờ); dùng cho timesfm vì nó chậm trên CPU")
    fb.add_argument("--context", type=int, help="số bước nhìn lại của timesfm (mặc định 1024, khoảng 1 tuần)")
    fb.set_defaults(func=cmd_forecast_bench)

    fx = sub.add_parser("forecast-explain", help="TFT dựa vào biến nào, nhìn lại bao xa (hình + bảng)")
    fx.add_argument("--scenario", required=True)
    fx.add_argument("--model", default="tft_q")
    fx.add_argument("--windows", type=int, default=4000, help="số window val lấy ngẫu nhiên để tính trung bình")
    fx.set_defaults(func=cmd_forecast_explain)

    tr = sub.add_parser("train", help="train policy RL (PPO, DQN, A2C, PPO-Lagrangian), chọn checkpoint theo val")
    tr.add_argument("--scenario", required=True)
    tr.add_argument("--algo", default="ppo", choices=["ppo", "ppo_lag", "dqn", "a2c"])
    tr.add_argument("--obs", default="base", help="base (không có dự báo) hoặc fcast:<model>, ví dụ fcast:tft_q")
    tr.add_argument("--tag", help="nhãn phân biệt các lần train khác tham số, ví dụ wv20")
    tr.add_argument("--spec", help="viết gọn thay cho --algo/--obs/--tag, ví dụ ppo:fcast:tft_q@wv20")
    tr.add_argument("--seeds", "--seed", type=int, nargs="+", default=[0], help="các seed, ví dụ --seeds 0 1 2 3 4")
    tr.add_argument("--jobs", type=int, default=1, help="số seed train song song (mỗi seed một tiến trình)")
    tr.add_argument("--quick", action="store_true", help="thử nhanh: 20.000 bước, vài phút mỗi seed")
    tr.add_argument("--timesteps", type=int, help="số bước train mỗi seed (mặc định 500.000)")
    tr.add_argument("--eval-every", type=int, help="cứ bao nhiêu bước thì chấm val (mặc định 25.000)")
    tr.add_argument("--val-days", type=int, help="số ngày val mỗi institution để chọn checkpoint (mặc định 3)")
    tr.add_argument("--horizon", type=int, help="số bước dự báo đưa vào quan sát (mặc định 3)")
    tr.add_argument("--no-calendar", action="store_true", help="bỏ sin/cos giờ và thứ khỏi quan sát")
    tr.add_argument("--action", choices=["delta", "margin"],
                    help="delta: thêm -2..+2 instance (mặc định); margin: chọn hệ số an toàn nhân với tải tham chiếu")
    tr.add_argument("--memory", action="store_true", help="thêm hành động trước vào quan sát (2 số)")
    tr.add_argument("--stabilize", help="lọc lệnh scale-in khi train và evaluate, ví dụ o1 hoặc o1+sm "
                                        "(xem nfvscale/policies/modifiers/scale_in.py)")
    tr.add_argument("--w-v", type=float, help="weight của V trong reward (mặc định 10)")
    tr.add_argument("--c-ref", type=float, help="chia chi phí cho hằng số chung này thay vì c_max của từng "
                                                 "institution, ví dụ 10")
    tr.add_argument("--w-c", type=float, help="weight của chi phí trong reward (mặc định 1)")
    tr.add_argument("--report", action="store_true", help="không train, chỉ in lại bảng tổng kết các seed đã train")
    tr.set_defaults(func=cmd_train)

    rx = sub.add_parser("run-exp", help="chạy thí nghiệm TN1-TN6 theo file cấu hình trong configs/experiments")
    rx.add_argument("experiments", nargs="*", help="tên hoặc đường dẫn file YAML, ví dụ tn2_main "
                                                  "(bỏ trống để xem danh sách)")
    rx.add_argument("--quick", action="store_true", help="bản thử nhỏ, ghi riêng vào results/experiments_quick")
    rx.add_argument("--force", action="store_true", help="làm lại cả các bước đã có kết quả (train lại model)")
    rx.add_argument("--jobs", type=int, default=1, help="số seed RL train song song")
    rx.add_argument("--only", nargs="+", metavar="ID", help="chỉ chạy các bước có id này")
    rx.set_defaults(func=cmd_run_exp)

    rp = sub.add_parser("report", help="gom kết quả các thí nghiệm thành CSV, Markdown, PNG (reports/thesis)")
    rp.add_argument("--out", help="thư mục báo cáo (mặc định reports/thesis)")
    rp.add_argument("--quick", action="store_true", help="báo cáo cho bản thử --quick")
    rp.add_argument("--experiments", nargs="+", help="chỉ các thí nghiệm này")
    rp.set_defaults(func=cmd_report)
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
