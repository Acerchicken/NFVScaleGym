"""Nhóm lệnh dự báo: forecast-train, forecast-bench, forecast-explain."""
from __future__ import annotations

import json

import pandas as pd

from nfvscale.forecast.registry import H_DEFAULT, NEURAL, SIMPLE, is_tft


def cmd_forecast_train(args) -> int:
    from nfvscale.forecast.neural_common import train
    from nfvscale.scenario import load_scenario

    scn = load_scenario(args.scenario)
    out = train(scn, args.model, H=args.horizon, quick=args.quick, max_epochs=args.epochs,
                batches_per_epoch=args.batches, max_series=args.max_series, batch_size=args.batch_size)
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


def register(sub) -> None:
    ft = sub.add_parser("forecast-train", help="train forecaster TFT hoặc LSTM quantile")
    ft.add_argument("--scenario", required=True)
    ft.add_argument("--model", required=True, choices=NEURAL,
                    help="tft_q_nocal = TFT không có calendar feature (TN1)")
    ft.add_argument("--quick", action="store_true", help="thử nhanh: 20 institution, 2 epoch x 20 batch (vài chục giây)")
    ft.add_argument("--epochs", type=int, help="số epoch tối đa (mặc định 30; dừng sớm nếu val không tốt lên 4 epoch)")
    ft.add_argument("--batches", type=int, help="số batch mỗi epoch (mặc định 300)")
    ft.add_argument("--batch-size", type=int, default=128)
    ft.add_argument("--max-series", type=int, help="chỉ dùng N institution đầu")
    ft.add_argument("--horizon", type=int, default=H_DEFAULT, help="số bước dự báo H (mặc định 6 = 1 giờ)")
    ft.set_defaults(func=cmd_forecast_train)

    fb = sub.add_parser("forecast-bench", help="dự báo trên một tập, lưu cache dự báo, chấm điểm các model")
    fb.add_argument("--scenario", required=True)
    fb.add_argument("--models", nargs="+", default=[*SIMPLE, "lstm_q", "tft_q"],
                    help="thêm timesfm để so foundation model của Google (cần pip install -e \".[foundation]\")")
    fb.add_argument("--split", default="val", choices=["train", "val", "test"])
    fb.add_argument("--series", default="all", choices=["train", "unseen", "all"],
                    help="nhóm institution in trong bảng (cache luôn có mọi institution của scenario)")
    fb.add_argument("--horizon", type=int, default=H_DEFAULT, help="H của các bộ đơn giản (bộ nơ-ron dùng H lúc train)")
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
