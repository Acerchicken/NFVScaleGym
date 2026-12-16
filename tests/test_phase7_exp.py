"""Bước 7: run-exp chạy các loại bước trên dữ liệu giả, manifest ghi commit và cấu hình, report ra CSV/MD/PNG."""
import json

import pandas as pd
import pytest
import yaml

from nfvscale.cli import main
from nfvscale.exp.reports.common import family
from nfvscale.exp.runner import load_experiment, variants_of
from test_phase4_env import fake_scn  # noqa: F401

pytest.importorskip("stable_baselines3")
POLS = ["threshold", "hpa", "oracle", "fcast:season_day", "fcast:season_day:p70"]


def _write(dir_, name, report, steps, scn):
    f = dir_ / f"{name}.yaml"
    f.write_text(yaml.safe_dump({"name": name, "title": name.upper(), "scenario": scn, "report": report,
                                 "steps": steps}, allow_unicode=True), encoding="utf-8")
    return str(f)


def test_variants_and_family():
    assert variants_of({}) == [("base", {})]
    assert variants_of({"sweep": {"startup_s": [0, 300]}}) == [("startup_s=0", {"startup_s": 0}),
                                                                ("startup_s=300", {"startup_s": 300})]
    v = variants_of({"include_base": True, "variants": [{"mu_scale": 0.8, "amplify": 2}]})
    assert v == [("base", {}), ("mu_scale=0.8,amplify=2", {"mu_scale": 0.8, "amplify": 2})]
    assert family("hpa:0.7") == "hpa" and family("fcast:tft_q:p70") == "fcast:tft_q"
    assert family("ppo:fcast:tft_q@wv20") == "ppo:fcast:tft_q" and family("oracle") == "oracle"
    assert family("ppo:fcast:tft_q@margin_wv5") == family("ppo:fcast:tft_q@margin") == "ppo:fcast:tft_q@margin"


def test_shipped_configs_parse():
    for n in ("tn1_forecast", "tn2_main", "tn3_startup", "tn4_pareto", "tn5_generalize", "tn6_sensitivity"):
        exp = load_experiment(n)
        assert exp.scenario == "A_fw_cesnet" and exp.steps and exp.report
    with pytest.raises(FileNotFoundError):
        load_experiment("tn9")


def test_run_exp_and_report(fake_scn, env_dirs, monkeypatch, capsys):
    monkeypatch.setenv("NFV_RUNS", str(env_dirs / "runs"))
    d = env_dirs
    ev = {"kind": "evaluate", "split": "val", "seeds": 2, "max_days": 1, "policies": POLS}
    bench = {"id": "bench", "kind": "forecast_bench", "split": "val", "models": ["naive", "season_day"]}
    files = [
        _write(d, "x_forecast", "forecast", [bench], fake_scn),
        _write(d, "x_main", "main", [
            {**bench, "id": "cache_train", "split": "train", "models": ["season_day"]},
            {"id": "ppo", "kind": "train", "spec": "ppo:fcast:season_day", "seeds": 1, "timesteps": 300},
            {**ev, "id": "test", "policies": POLS + ["ppo:fcast:season_day"]}], fake_scn),
        _write(d, "x_sweep", "sweep", [{**ev, "id": "s", "sweep": {"startup_s": [0, 300]}}], fake_scn),
        _write(d, "x_pareto", "pareto", [{**ev, "id": "lv", "policies": ["hpa:0.5", "hpa:0.8", "oracle",
                                                                          "fcast:season_day:p50"]}], fake_scn),
        _write(d, "x_gen", "generalization", [{**ev, "id": "train"}, {**ev, "id": "unseen", "series": "unseen"}],
               fake_scn),
        _write(d, "x_sens", "sensitivity", [{**ev, "id": "w", "include_base": True,
                                             "variants": [{"mu_scale": 0.8}, {"amplify": 2}]}], fake_scn),
    ]
    assert main(["run-exp", *files]) == 0
    root = env_dirs / "results/experiments"
    man = json.loads((root / "x_main/manifest.json").read_text(encoding="utf-8"))
    assert [s["id"] for s in man["steps"]] == ["cache_train", "ppo", "test"]
    assert {"git", "versions", "config", "time"} <= set(man) and (root / "x_main/config.yaml").exists()
    assert (root / "x_main/ppo/train_summary.csv").exists()
    ep = pd.read_csv(root / "x_main/test/base/episodes.csv")
    assert "ppo:fcast:season_day" in set(ep["policy"])
    assert {p.name for p in (root / "x_sweep/s").iterdir()} == {"startup_s=0", "startup_s=300"}
    meta = json.loads((root / "x_sens/w/mu_scale=0.8/meta.json").read_text(encoding="utf-8"))
    assert meta["mu_scale"] == 0.8 and meta["git"]

    # chạy lại: bước train được bỏ qua vì seed đã train
    capsys.readouterr()
    assert main(["run-exp", files[1], "--only", "ppo"]) == 0
    assert "đã train, bỏ qua" in capsys.readouterr().out

    out = env_dirs / "thesis"
    assert main(["report", "--out", str(out)]) == 0
    for name in ("x_forecast", "x_main", "x_sweep", "x_pareto", "x_gen", "x_sens"):
        assert (out / f"{name}.md").exists() and (out / f"{name}.csv").exists(), name
    for png in ("x_forecast.png", "x_main_pareto.png", "x_sweep.png", "x_pareto.png", "x_sens.png"):
        assert (out / png).stat().st_size > 1000, png
    md = (out / "x_sweep.md").read_text(encoding="utf-8")
    assert "Lợi ích của dự báo" in md and "startup time" in md
    assert "x_gen.md" in (out / "README.md").read_text(encoding="utf-8")
    assert "Welch" in (out / "x_main.md").read_text(encoding="utf-8")


def test_quick_mode_keeps_rl_models_apart(fake_scn, env_dirs, monkeypatch):
    monkeypatch.setenv("NFV_RUNS", str(env_dirs / "runs"))
    monkeypatch.delenv("NFV_RL_ROOT", raising=False)
    f = _write(env_dirs, "x_q", "main", [{"id": "t", "kind": "evaluate", "split": "val", "seeds": 5,
                                           "policies": ["hpa", "oracle"]}], fake_scn)
    assert main(["run-exp", f, "--quick"]) == 0
    import os
    assert os.environ["NFV_RL_ROOT"].endswith("rl_quick")
    monkeypatch.delenv("NFV_RL_ROOT")
    meta = json.loads((env_dirs / "results/experiments_quick/x_q/t/base/meta.json").read_text(encoding="utf-8"))
    assert meta["seeds"] == [0, 1]
    assert main(["report", "--quick", "--out", str(env_dirs / "tq")]) == 0
