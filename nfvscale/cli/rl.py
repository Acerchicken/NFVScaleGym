"""Lệnh train: train policy RL."""
from __future__ import annotations

import pandas as pd

from nfvscale.rl.spec import ALGOS, RLSpec


def cmd_train(args) -> int:
    from nfvscale.env.observation import RewardWeights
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


def register(sub) -> None:
    tr = sub.add_parser("train", help="train policy RL (PPO, DQN, A2C, PPO-Lagrangian), chọn checkpoint theo val")
    tr.add_argument("--scenario", required=True)
    tr.add_argument("--algo", default="ppo", choices=ALGOS)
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
