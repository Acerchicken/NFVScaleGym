"""Lệnh run-exp: chạy một thí nghiệm (TN1-TN6) mô tả trong configs/experiments/<tên>.yaml.

File YAML gồm tên, scenario, kiểu báo cáo (report) và danh sách bước (steps). Mỗi bước có id (tên thư mục kết quả),
kind (loại việc) và tham số của loại đó:
  forecast_train     model                                  train TFT/LSTM (bỏ qua nếu đã có, trừ khi --force)
  forecast_bench     models, split, series, every           dự báo, lưu cache, chấm điểm (bench_<split>.csv)
  forecast_explain   models, windows                        weight chọn biến và attention của TFT
  train              spec, seeds, w_v, w_c, timesteps,       train policy RL (bỏ qua seed đã train, trừ khi --force)
                     action (delta | margin), c_ref
  evaluate           policies, split, series, seeds,        chạy policy rồi compare; sweep/variants để ghi đè
                     max_days, sweep | variants              tham số (startup_s, sla_ms, amplify, mu_scale)
Ví dụ sweep: {startup_s: [0, 60, 300]} chạy 3 lần, mỗi lần một giá trị. variants: [{mu_scale: 0.8}, {amplify: 2}].

Kết quả ở results/experiments/<tên>/<id>/..., kèm manifest.json ghi commit git, file cấu hình và thời gian từng bước.
--quick: bản thử nhỏ (ít ngày, ít seed, PPO 20.000 bước) ghi vào results/experiments_quick và runs/rl_quick,
để không lẫn với kết quả thật.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from nfvscale.paths import REPO_ROOT, results_root, runs_root
from nfvscale.scenario import Scenario, load_scenario, with_overrides
from nfvscale.stamp import stamp

EXP_DIR = REPO_ROOT / "configs" / "experiments"
QUICK = {"seeds": 2, "max_days": 2}


@dataclass
class Context:
    scn: Scenario
    out: Path
    quick: bool = False
    force: bool = False
    jobs: int = 1
    log: object = print


@dataclass
class Experiment:
    name: str
    title: str
    scenario: str
    report: str
    steps: list[dict]
    path: Path
    raw: dict = field(repr=False, default_factory=dict)


def experiment_names() -> list[str]:
    return sorted(p.stem for p in EXP_DIR.glob("*.yaml"))


def load_experiment(name_or_path: str) -> Experiment:
    path = Path(name_or_path)
    if not path.suffix:
        path = EXP_DIR / f"{name_or_path}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Không thấy thí nghiệm '{name_or_path}'. Có: {', '.join(experiment_names())}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    steps = raw.get("steps") or []
    for i, st in enumerate(steps):
        if st.get("kind") not in STEPS:
            raise KeyError(f"{path.name}, bước {i + 1}: kind '{st.get('kind')}' không có. Có: {', '.join(STEPS)}")
        st.setdefault("id", f"{i + 1}_{st['kind']}")
    ids = [st["id"] for st in steps]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path.name}: id của các bước phải khác nhau ({ids})")
    return Experiment(raw["name"], raw.get("title", raw["name"]), raw["scenario"], raw.get("report", ""), steps,
                      path, raw)


def experiments_root(quick: bool = False) -> Path:
    return results_root() / ("experiments_quick" if quick else "experiments")


# ---------------------------------------------------------------------------- các loại bước
def step_forecast_train(st: dict, ctx: Context) -> dict:
    from nfvscale.forecast.neural_common import runs_dir, train
    model = st["model"]
    if (runs_dir(ctx.scn, model) / "best.ckpt").exists() and not ctx.force:
        ctx.log(f"  {model} đã train, bỏ qua (thêm --force để train lại)")
        return {"skipped": True}
    out = train(ctx.scn, model, quick=ctx.quick, max_epochs=st.get("epochs"), log=ctx.log)
    return {"model_dir": str(out)}


def step_forecast_bench(st: dict, ctx: Context) -> dict:
    from nfvscale.forecast.bench import bench
    from nfvscale.forecast.runtime import forecast_dir
    split = st.get("split", "test")
    res = bench(ctx.scn, st["models"], split, st.get("series", "all"), use_cache=ctx.quick or st.get("use_cache", False),
                every=st.get("every", 1), log=ctx.log)
    res.to_csv(ctx.out / f"bench_{split}.csv", index=False)
    return {"cache_dir": str(forecast_dir(ctx.scn))}


def step_forecast_explain(st: dict, ctx: Context) -> dict:
    from nfvscale.forecast.explain import explain
    out = {}
    for model in st.get("models", ["tft_q"]):
        rep = explain(ctx.scn, st.get("windows", 500 if ctx.quick else 4000), model)
        shutil.copy(Path(rep["dir"]) / "explain.json", ctx.out / f"explain_{model}.json")
        shutil.copy(rep["png"], ctx.out / f"explain_{model}.png")
        out[model] = rep["dir"]
    return out


def step_train(st: dict, ctx: Context) -> dict:
    from nfvscale.env.observation import RewardWeights
    from nfvscale.rl.spec import RLSpec
    from nfvscale.rl.train import TrainConfig, summarize, train
    spec = RLSpec.parse(st["spec"])
    seeds = list(range(min(st.get("seeds", 5), QUICK["seeds"]) if ctx.quick else st.get("seeds", 5)))
    todo = seeds if ctx.force else [s for s in seeds if s not in spec.trained_seeds(ctx.scn.name)]
    if todo:
        w = RewardWeights(**{k: float(st[k]) for k in ("w_v", "w_c", "w_s", "c_ref") if k in st})
        cfg = TrainConfig.make(ctx.quick, timesteps=None if ctx.quick else st.get("timesteps"), weights=w,
                               action=st.get("action"), memory=st.get("memory"), stabilize=st.get("stabilize"))
        rep = train(ctx.scn, spec, todo, cfg, jobs=ctx.jobs, log=ctx.log)
    else:
        ctx.log(f"  {spec}: các seed {seeds} đã train, bỏ qua (thêm --force để train lại)")
        rep = summarize(ctx.scn, spec)
    rep["rows"].to_csv(ctx.out / "train_summary.csv", index=False)
    checks = [{"ok": bool(ok), "check": msg} for ok, msg in rep["checks"]]
    (ctx.out / "train_checks.json").write_text(json.dumps(checks, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"spec": str(spec), "seeds": seeds, "trained": todo, "model_dir": str(rep["dir"])}


def variants_of(st: dict) -> list[tuple[str, dict]]:
    """[(nhãn, tham số ghi đè)]. Không có sweep/variants thì chỉ có ('base', {})."""
    out = [("base", {})] if st.get("include_base", "sweep" not in st and "variants" not in st) else []
    for key, values in (st.get("sweep") or {}).items():
        out += [(f"{key}={v:g}", {key: v}) for v in values]
    for v in st.get("variants") or []:
        out.append((",".join(f"{k}={x:g}" for k, x in v.items()), dict(v)))
    return out


def step_evaluate(st: dict, ctx: Context) -> dict:
    from nfvscale.eval.compare import compare
    from nfvscale.eval.run import evaluate
    seeds = min(st.get("seeds", 5), QUICK["seeds"]) if ctx.quick else st.get("seeds", 5)
    max_days = QUICK["max_days"] if ctx.quick else st.get("max_days")
    out = {}
    for label, ov in variants_of(st):
        scn = with_overrides(ctx.scn, **ov) if ov else ctx.scn
        d = ctx.out / label
        ctx.log(f"  biến thể {label}")
        evaluate(scn, st["policies"], st.get("split", "test"), list(range(seeds)), st.get("series", "train"),
                 max_days, d, log=ctx.log)
        compare(d, st.get("ref"))
        out[label] = str(d)
    return {"runs": out}


STEPS = {"forecast_train": step_forecast_train, "forecast_bench": step_forecast_bench,
         "forecast_explain": step_forecast_explain, "train": step_train, "evaluate": step_evaluate}


# ---------------------------------------------------------------------------- chạy cả thí nghiệm
def run_experiment(name_or_path: str, quick: bool = False, force: bool = False, jobs: int = 1,
                   only: list[str] | None = None, log=print) -> Path:
    exp = load_experiment(name_or_path)
    if quick:   # model RL của bản thử để riêng, không ghi đè model thật
        os.environ["NFV_RL_ROOT"] = str(runs_root() / "rl_quick")
    root = experiments_root(quick) / exp.name
    root.mkdir(parents=True, exist_ok=True)
    shutil.copy(exp.path, root / "config.yaml")
    manifest_path = root / "manifest.json"
    old = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    done = {s["id"]: s for s in old.get("steps", [])}
    manifest = {"name": exp.name, "title": exp.title, "report": exp.report, "scenario": exp.scenario,
                "config_file": str(exp.path.relative_to(REPO_ROOT)) if exp.path.is_relative_to(REPO_ROOT)
                else str(exp.path), "config": exp.raw, "quick": quick, **stamp(), "steps": []}
    scn = load_scenario(exp.scenario)
    log(f"Thí nghiệm {exp.name}: {exp.title}{' (bản thử --quick)' if quick else ''}")
    for i, st in enumerate(exp.steps, 1):
        if only and st["id"] not in only:
            if st["id"] in done:
                manifest["steps"].append(done[st["id"]])
            continue
        out = root / st["id"]
        out.mkdir(parents=True, exist_ok=True)
        log(f"\n[{i}/{len(exp.steps)}] {st['id']} ({st['kind']})")
        t0 = time.time()
        res = STEPS[st["kind"]](st, Context(scn, out, quick, force, jobs, log))
        rec = {"id": st["id"], "kind": st["kind"], "seconds": round(time.time() - t0), "dir": str(out),
               "finished": stamp()["time"], **res}
        manifest["steps"].append(rec)
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return root
