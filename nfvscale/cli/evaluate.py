"""Nhóm lệnh đánh giá policy: evaluate, compare, plot-day."""
from __future__ import annotations

import pandas as pd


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


def register(sub) -> None:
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
