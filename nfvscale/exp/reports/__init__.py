"""Lệnh report: gom kết quả các thí nghiệm đã chạy (run-exp) thành bảng CSV, Markdown và hình PNG cho luận văn.

Đọc results/experiments/<tên>/ (manifest.json cho biết kiểu báo cáo), ghi reports/thesis/:
  <tên>.md, <tên>*.csv, <tên>*.png   một bộ cho mỗi thí nghiệm
  README.md                            mục lục: thí nghiệm nào, chạy từ commit nào, file cấu hình nào
Kiểu báo cáo (khóa report trong file YAML), mỗi kiểu một file trong thư mục này:
  forecast        TN1  bảng MAE, pinball, cov90 của các forecaster; calendar feature giúp bao nhiêu
  main            TN2  bảng chính mọi policy (trung bình ± độ lệch qua seed), so từng ngày, Welch, hình Pareto
  sweep           TN3  V và chi phí theo một tham số (startup time); lợi ích của dự báo so với hpa
  pareto          TN4  đường Pareto chi phí - vi phạm của từng họ policy khi đổi tham số
  generalization  TN5  institution chưa thấy (unseen) so với institution dùng để train
  sensitivity     TN6  mỗi policy thay đổi ra sao khi μ, intra-step fluctuation, SLA khác giả định
"""
from __future__ import annotations

import json
from pathlib import Path

from nfvscale.exp.reports import forecast, generalization, main, pareto, sensitivity, sweep
from nfvscale.exp.runner import experiments_root
from nfvscale.paths import REPO_ROOT

REPORTERS = {"forecast": forecast.report, "main": main.report, "sweep": sweep.report, "pareto": pareto.report,
             "generalization": generalization.report, "sensitivity": sensitivity.report}


def report(out_dir: Path | None = None, quick: bool = False, names: list[str] | None = None, log=print) -> Path:
    root = experiments_root(quick)
    out = Path(out_dir) if out_dir else REPO_ROOT / "reports" / ("thesis_quick" if quick else "thesis")
    out.mkdir(parents=True, exist_ok=True)
    exps = sorted(p.parent for p in root.glob("*/manifest.json"))
    if names:
        exps = [e for e in exps if e.name in names]
    if not exps:
        raise FileNotFoundError(f"Chưa có thí nghiệm nào đã chạy trong {root}. Chạy trước: python -m nfvscale run-exp ...")
    index = ["# Kết quả thí nghiệm", "", "| thí nghiệm | báo cáo | commit | file cấu hình | chạy lúc |", "|---|---|---|---|---|"]
    for e in exps:
        man = json.loads((e / "manifest.json").read_text(encoding="utf-8"))
        kind = man.get("report")
        if kind not in REPORTERS:
            log(f"  {e.name}: kiểu báo cáo '{kind}' không có, bỏ qua")
            continue
        try:
            sec = REPORTERS[kind](e, out, e.name)
        except FileNotFoundError as err:
            log(f"  {e.name}: chưa đủ kết quả ({err}), bỏ qua")
            continue
        git = man["git"]
        commit = git["commit"][:10] + (" (có sửa chưa commit)" if git.get("dirty") else "")
        head = [f"# {man['title']}", "",
                f"Scenario {man['scenario']}. Commit {commit}. Cấu hình {man['config_file']} "
                f"(bản chép: {e / 'config.yaml'}). Chạy lúc {man['time']}" + (", bản thử --quick." if man["quick"] else "."),
                ""]
        imgs = [f"![{f.stem}]({f.name})" for f in sec.files if f.parent == out]
        (out / f"{e.name}.md").write_text("\n".join(head + sec.lines + imgs) + "\n", encoding="utf-8")
        index.append(f"| {man['title']} | [{e.name}.md]({e.name}.md) | {commit} | {man['config_file']} | {man['time']} |")
        log(f"  {e.name}: {out / (e.name + '.md')}")
    (out / "README.md").write_text("\n".join(index) + "\n", encoding="utf-8")
    return out
