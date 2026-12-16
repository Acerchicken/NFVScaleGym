"""Nhóm lệnh thí nghiệm: run-exp, report."""
from __future__ import annotations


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
    from nfvscale.exp.reports import report

    out = report(args.out, quick=args.quick, names=args.experiments)
    print(f"Báo cáo: {out} (mục lục ở README.md)")
    return 0


def register(sub) -> None:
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
