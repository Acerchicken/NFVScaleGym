"""Bước 4: episode dùng chung, baseline, môi trường Gymnasium, evaluate/compare/plot-day trên dữ liệu giả."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from nfvscale.cli import main
from nfvscale.env import EpisodeRun, ScenarioData
from nfvscale.policies import make_policy
from nfvscale.scenario import load_scenario

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture
def fake_scn(fake_ts24, fake_agg23, env_dirs):
    """Scenario A thu nhỏ trên 4 institution giả: train 10 ngày, val 2 ngày, test 2 ngày."""
    assert main(["prepare", "cesnet_ts24"]) == 0
    assert main(["prepare", "cesnet_agg23"]) == 0
    raw = yaml.safe_load((REPO / "configs/scenarios/A_fw_cesnet.yaml").read_text(encoding="utf-8"))
    raw["name"] = "fake_A"
    raw["split"] = {"train": ["2023-10-09", "2023-10-19"], "val": ["2023-10-19", "2023-10-21"],
                    "test": ["2023-10-21", "2023-10-23"]}
    raw["series"] = {"train": ["inst_0000", "inst_0003"], "unseen": ["inst_0002"]}
    f = env_dirs / "fake_A.yaml"
    f.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    return str(f)


def test_scenario_days(fake_scn):
    scn = load_scenario(fake_scn)
    data = ScenarioData(scn, "train")
    assert set(data.series) == {"inst_0000", "inst_0003"}
    assert len(data.days("val")) == 4 and len(data.days("train")) == 20
    for s in data.series.values():
        assert s.c_min <= s.c_static <= s.c_max
    assert data.days("val")[0].lam.shape == (144,)


def test_episode_same_seed_same_world(fake_scn):
    scn = load_scenario(fake_scn)
    data = ScenarioData(scn, "train")
    dd = data.days("val")[0]
    intra = scn.make_intrastep()
    a, b = EpisodeRun(scn, dd, intra, seed=3), EpisodeRun(scn, dd, intra, seed=3)
    assert np.array_equal(a.G, b.G) and intra.enabled
    assert not np.array_equal(a.G, EpisodeRun(scn, dd, intra, seed=4).G)
    for run in (a, b):
        while not run.done:
            run.step(target=10)
    assert [r.as_dict() for r in a.results] == [r.as_dict() for r in b.results]


def _fake_run(rho, c_eff, c_total, step_s=600):
    return SimpleNamespace(results=[SimpleNamespace(rho=rho, c_eff=c_eff)], sim=SimpleNamespace(c_total=c_total),
                           scn=SimpleNamespace(step_s=step_s))


def test_hpa_formula_example():
    # CT11: 4 instance, bận 90 %, mục tiêu 60 %: trần(4 x 0,9 / 0,6) = 6
    hpa = make_policy("hpa:0.6")
    run = _fake_run(0.9, 4.0, 4)
    hpa.reset(run)
    assert hpa.act(run) == 6
    assert hpa.act(_fake_run(0.62, 4.0, 4)) == 4          # trong dung sai 10 %: giữ nguyên
    assert hpa.act(_fake_run(0.3, 4.0, 4)) == 2           # giảm


def test_threshold_needs_two_steps_and_cooldown():
    th = make_policy("threshold")
    run = _fake_run(0.9, 5, 5)
    th.reset(run)
    assert th.act(run) == 5              # mới 1 bước cao
    assert th.act(run) == 6              # 2 bước liền: +1
    assert th.act(_fake_run(0.9, 6, 6)) == 6 and th.act(_fake_run(0.9, 6, 6)) == 6   # nghỉ 2 bước
    assert th.act(_fake_run(0.3, 6, 6)) == 6 and th.act(_fake_run(0.3, 6, 6)) == 5


def test_policy_names():
    assert make_policy("hpa:0.7").target == 0.7 and make_policy("threshold:0.85,0.3").lo == 0.3
    with pytest.raises(KeyError):
        make_policy("khong_co")


def test_evaluate_compare_plot(fake_scn, capsys):
    assert main(["evaluate", "--scenario", fake_scn, "--seeds", "2"]) == 0
    out = capsys.readouterr().out
    run_dir = out.strip().splitlines()[-1].split("compare ")[-1].strip()
    assert (Path(run_dir) / "episodes.csv").exists() and (Path(run_dir) / "steps.parquet").exists()
    main(["compare", run_dir])   # dữ liệu giả quá đều nên không đòi thứ tự đạt; thứ tự được thử ở test_sanity_rules
    out = capsys.readouterr().out
    assert "oracle vi phạm gần 0" in out and "So từng ngày" in out and (Path(run_dir) / "pareto.png").exists()
    ep = pd.read_csv(Path(run_dir) / "episodes.csv")
    assert len(ep) == 4 * 4 * 2 and set(ep["policy"]) == {"static", "threshold", "hpa", "oracle"}
    mean = ep.groupby("policy")[["violation_rate", "inst_hours"]].mean()
    assert mean.loc["oracle", "violation_rate"] < 0.01
    assert mean.loc["oracle", "inst_hours"] == mean["inst_hours"].min()
    assert main(["plot-day", "--run", run_dir, "--day", "2023-10-19"]) == 0
    assert list((Path(run_dir) / "plots").glob("day_2023-10-19_*.png"))


def test_gym_env(fake_scn):
    from gymnasium.utils.env_checker import check_env

    from nfvscale.env import NFVScaleEnv
    env = NFVScaleEnv(fake_scn, forecast="perfect")
    check_env(env, skip_render_check=True)
    assert env.observation_space.shape == (6 + 2 + 3 + 4 + 6,)
    assert NFVScaleEnv(fake_scn, calendar=False).observation_space.shape == (11,)
    obs, info = env.reset(seed=0)
    total, n, done = 0.0, 0, False
    while not done:
        obs, r, done, trunc, info = env.step(2)   # giữ nguyên
        billed = info["inst_hours"] * 3600 / 600
        assert r == pytest.approx(-(10 * info["V"] + billed / info["c_max"]))
        total, n = total + r, n + 1
    assert n == 144 and np.isfinite(total)


def test_gym_env_eval_mode_is_deterministic(fake_scn):
    from nfvscale.env import NFVScaleEnv
    env = NFVScaleEnv(fake_scn, split="val", mode="eval")
    opts = {"series": "inst_0000", "day": "2023-10-19", "seed": 7}

    def roll():
        env.reset(options=opts)
        return [env.step(a % 5)[1] for a in range(144)]
    assert roll() == roll()
    assert env.run.mu_scale == 1.0 and env.run.startup_scale == 1.0


def test_sanity_rules():
    from nfvscale.eval.compare import sanity
    good = pd.DataFrame({"violation_rate": [0.002, 0.06, 0.09, 0.001], "inst_hours": [170, 90, 80, 78]},
                        index=["static", "hpa", "threshold", "oracle"])
    assert all(c["ok"] for c in sanity(good))
    # số thật của anh Dương 01/11: threshold rẻ hơn oracle 4 % nhưng vi phạm gấp 31 lần -> vẫn đạt
    duong = pd.DataFrame({"violation_rate": [0.0082, 0.1038, 0.0677, 0.0033],
                          "inst_hours": [177.14, 74.72, 85.01, 78.16]}, index=["static", "threshold", "hpa", "oracle"])
    assert all(c["ok"] for c in sanity(duong))
    cheat = duong.copy()
    cheat.loc["threshold", "violation_rate"] = 0.002   # vừa rẻ hơn vừa ít vi phạm hơn oracle: phải báo SAI
    assert not all(c["ok"] for c in sanity(cheat))
    bad = good.copy()
    bad.loc["oracle", "inst_hours"] = 200          # oracle đắt hơn static: phải báo SAI
    assert not all(c["ok"] for c in sanity(bad))
