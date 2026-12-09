"""Bước 6: tên cấu hình RL, quan sát/reward dùng chung, train (bản tí hon), RLPolicy trong evaluate, ghi đè tham số."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nfvscale.cli import main
from nfvscale.env import EpisodeRun, ObsConfig, RewardWeights, ScenarioData, observe
from nfvscale.env.episode import lead_steps
from nfvscale.env.observation import episode_reward
from nfvscale.policies import make_policy
from nfvscale.policies.baselines import quantile_weight
from nfvscale.rl.spec import RLSpec, is_rl
from nfvscale.scenario import load_scenario, with_overrides
from test_phase4_env import fake_scn  # noqa: F401

pytest.importorskip("stable_baselines3")


@pytest.fixture
def rl_dirs(env_dirs, monkeypatch):
    monkeypatch.setenv("NFV_RUNS", str(env_dirs / "runs"))
    return env_dirs / "runs" / "rl"


def test_spec_names():
    s = RLSpec.parse("ppo:fcast:tft_q@wv20")
    assert (s.algo, s.obs, s.tag, s.forecast) == ("ppo", "fcast:tft_q", "wv20", "tft_q")
    assert s.dirname == "ppo-fcast-tft_q@wv20" and str(s) == "ppo:fcast:tft_q@wv20"
    d = RLSpec.parse("dqn")
    assert d.obs == "base" and d.forecast is None and RLSpec.parse("ppo_lag").sb3_algo == "ppo"
    assert is_rl("a2c:base") and not is_rl("hpa:0.6") and not is_rl("fcast:tft_q")
    with pytest.raises(KeyError):
        RLSpec.parse("sac")
    with pytest.raises(ValueError):
        RLSpec.parse("ppo:tft_q")


def test_env_and_evaluate_share_obs_and_reward(fake_scn):
    """Môi trường Gym và evaluate dùng cùng hàm quan sát và reward: tổng reward của env bằng episode_reward."""
    from nfvscale.env import NFVScaleEnv
    env = NFVScaleEnv(fake_scn, split="val", mode="eval", forecast="perfect", horizon=2)
    obs, _ = env.reset(options={"series": "inst_0000", "day": "2023-10-19", "seed": 3})
    assert np.array_equal(obs, observe(env.run, ObsConfig(True, "perfect", 2), env.forecaster))
    rng = np.random.default_rng(0)
    total, done = 0.0, False
    while not done:
        obs, r, done, _, _ = env.step(int(rng.integers(5)))
        total += r
    assert total == pytest.approx(episode_reward(env.run, RewardWeights()))
    env.set_violation_weight(25)
    assert env.w.w_v == 25


def test_margin_action(fake_scn):
    """Action margin: m = 1 với dự báo cho đúng số instance của luật fcast; một bước đổi được hơn 2 instance;
    action delta giữ nghĩa cũ."""
    from nfvscale.env import MARGINS, NFVScaleEnv
    from nfvscale.env.observation import ActionMap
    with pytest.raises(ValueError):
        ObsConfig(action="jump")
    env = NFVScaleEnv(fake_scn, split="val", mode="eval", forecast="perfect", action="margin")
    assert env.action_space.n == len(MARGINS) == ObsConfig(action="margin").n_actions
    env.reset(options={"series": "inst_0000", "day": "2023-10-19", "seed": 3})
    fc = make_policy("fcast:perfect")
    fc.reset(env.run)
    one = int(np.flatnonzero(MARGINS == 1.0)[0])
    jumps = []
    for t in range(40):
        want = fc.act(env.run)
        assert env.amap.target(env.run, one) == want
        before = env.run.sim.c_total
        env.step(int(np.argmax(MARGINS)) if t % 2 else 0)   # xen kẽ m lớn nhất và nhỏ nhất
        jumps.append(abs(env.run.results[-1].target - before))
    assert max(jumps) > 2
    # không có dự báo: tải tham chiếu là tải lớn nhất 3 bước gần nhất
    base = NFVScaleEnv(fake_scn, split="val", mode="eval", action="margin")
    base.reset(options={"series": "inst_0000", "day": "2023-10-19", "seed": 3})
    run = base.run
    assert base.amap.reference_load(run) == pytest.approx(np.nanmax(run.data.window(run.t - 3, run.t)))
    # delta: cùng nghĩa với trước (thêm ACTIONS[a] instance)
    d = ActionMap(ObsConfig())
    d.reset(run)
    assert d.target(run, 4) == run.sim.c_total + 2 and d.target(run, 0) == run.sim.c_total - 2


def test_reward_common_cost_norm():
    """c_ref chung: chi phí một instance như nhau ở mọi institution; không đặt thì chia cho c_max như cũ."""
    from types import SimpleNamespace
    from nfvscale.env.observation import step_reward
    r = SimpleNamespace(V=0.1, inst_hours=10 * 600 / 3600, target=10)
    old = RewardWeights()
    assert step_reward(r, 10, 40, 600, old) == pytest.approx(-(1 + 10 / 40))
    new = RewardWeights(c_ref=10)
    assert step_reward(r, 10, 40, 600, new) == step_reward(r, 10, 3, 600, new) == pytest.approx(-(1 + 1))


def test_train_margin_then_evaluate(fake_scn, rl_dirs):
    """Model train với action margin ghi action vào train_info, và RLPolicy dùng lại đúng kiểu action đó."""
    from nfvscale.rl.train import TrainConfig, train
    scn = load_scenario(fake_scn)
    train(scn, "ppo:base@margin", [0], TrainConfig(timesteps=600, n_envs=2, eval_every=600, val_days=1,
                                                   action="margin"))
    info = json.loads((rl_dirs / "fake_A" / "ppo-base@margin" / "seed0" / "train_info.json").read_text("utf-8"))
    assert info["obs"]["action"] == "margin"
    pol = make_policy("ppo:base@margin")
    run = EpisodeRun(scn, ScenarioData(scn, "train").days("val")[0], scn.make_intrastep(), seed=0)
    pol.reset(run)
    assert pol._current.cfg.action == "margin"
    while not run.done:
        run.step(target=pol.act(run))
    assert len(run.results) == run.data.steps


def test_train_tiny_then_evaluate(fake_scn, rl_dirs, capsys):
    from nfvscale.rl.train import TrainConfig, summarize, train
    scn = load_scenario(fake_scn)
    cfg = TrainConfig(timesteps=1200, n_envs=2, eval_every=600, val_days=1, horizon=2)
    rep = train(scn, "ppo:fcast:perfect", [0, 1], cfg)
    d = rl_dirs / "fake_A" / "ppo-fcast-perfect"
    for k in (0, 1):
        for f in ("model_best.zip", "model_last.zip", "val_curve.csv", "train_curve.csv", "train_info.json"):
            assert (d / f"seed{k}" / f).exists(), f
        assert any((d / f"seed{k}" / "tb").rglob("events.out.tfevents.*"))
    info = json.loads((d / "seed0" / "train_info.json").read_text(encoding="utf-8"))
    assert info["obs"] == {"calendar": True, "forecast": "perfect", "horizon": 2, "action": "delta"} and "git" in info
    val = pd.read_csv(d / "seed0" / "val_curve.csv")
    assert list(val["timesteps"])[:2] == [0, 600] and val["best"].any()
    assert len(rep["rows"]) == 2 and len(rep["checks"]) == 2
    assert set(json.loads((d / "reference.json").read_text())) >= {"threshold", "hpa"}
    assert len(summarize(scn, "ppo:fcast:perfect")["rows"]) == 2

    # evaluate dùng model đã train: seed 0 -> seed0, seed 1 -> seed1, seed 2 (chưa train) -> seed0
    pol = make_policy("ppo:fcast:perfect")
    data = ScenarioData(scn, "train")
    dd = data.days("val")[0]
    for s, want in ((0, 0), (1, 1), (2, 0)):
        pol.reset(EpisodeRun(scn, dd, scn.make_intrastep(), seed=s))
        assert pol._current is pol._loaded[want]
    assert main(["evaluate", "--scenario", fake_scn, "--policies", "threshold", "ppo:fcast:perfect",
                 "--seeds", "2", "--max-days", "1"]) == 0
    out = capsys.readouterr().out
    ep = pd.read_csv(Path(out.strip().splitlines()[-1].split("compare ")[-1].strip()) / "episodes.csv")
    assert set(ep["policy"]) == {"threshold", "ppo:fcast:perfect"}
    with pytest.raises(FileNotFoundError, match="train"):
        make_policy("a2c").reset(EpisodeRun(scn, dd, scn.make_intrastep(), seed=0))


def test_train_cli_other_algos(fake_scn, rl_dirs, capsys):
    for spec in ("dqn", "a2c", "ppo_lag"):
        main(["train", "--scenario", fake_scn, "--spec", spec, "--timesteps", "800", "--eval-every", "400",
              "--val-days", "1"])
        out = capsys.readouterr().out
        assert "Điều kiện đạt của bước 6" in out and "KẾT LUẬN" in out
        assert (rl_dirs / "fake_A" / f"{spec}-base" / "seed0" / "model_best.zip").exists()
    info = json.loads((rl_dirs / "fake_A" / "ppo_lag-base" / "seed0" / "train_info.json").read_text(encoding="utf-8"))
    assert info["final_beta"] is not None and info["final_beta"] != 10.0   # beta đã được cập nhật
    assert main(["train", "--scenario", fake_scn, "--spec", "dqn", "--report"]) in (0, 1)
    with pytest.raises(FileNotFoundError, match="forecast-bench"):
        main(["train", "--scenario", fake_scn, "--algo", "ppo", "--obs", "fcast:holt_winters", "--timesteps", "100"])


def test_overrides(fake_scn, capsys):
    scn = load_scenario(fake_scn)
    s0 = with_overrides(scn, startup_s=0)
    assert lead_steps(s0) == 0 and s0.profile.startup.dist == "fixed" and s0.name == scn.name
    s5 = with_overrides(scn, startup_s=300)
    assert s5.profile.startup.p90_s == 600 and lead_steps(s5) == 1
    loose = with_overrides(scn, sla_ms=12)
    assert loose.profile.rho_sla > scn.profile.rho_sla
    with pytest.raises(ValueError):
        with_overrides(scn, sla_ms=0.5)
    slow = with_overrides(scn, mu_scale=0.8, amplify=2)
    dd = ScenarioData(slow, "train").days("val")[0]
    run = EpisodeRun(slow, dd, slow.make_intrastep(), seed=0)
    assert run.sim.mu == pytest.approx(0.8 * scn.profile.capacity) and run.intra.amplify == 2
    assert slow.overrides == {"mu_scale": 0.8, "amplify": 2}
    with pytest.raises(KeyError):
        with_overrides(scn, gia_dien=1)
    assert main(["evaluate", "--scenario", fake_scn, "--policies", "hpa", "--seeds", "1", "--max-days", "1",
                 "--set", "startup_s=120", "mu_scale=0.9"]) == 0
    out = capsys.readouterr().out
    meta = json.loads((Path(out.strip().splitlines()[-1].split("compare ")[-1].strip()) / "meta.json").read_text(
        encoding="utf-8"))
    assert meta["overrides"] == {"startup_s": 120.0, "mu_scale": 0.9} and meta["startup_median_s"] == 120


def test_forecast_quantile_levels():
    assert quantile_weight("p50") == 0 and quantile_weight("p90") == pytest.approx(1)
    assert quantile_weight("p70") == pytest.approx(0.409, abs=1e-3)
    assert quantile_weight("p95") == pytest.approx(1.283, abs=1e-3)
    assert make_policy("fcast:perfect:p95").k == pytest.approx(1.283, abs=1e-3)
    for bad in ("p40", "q90", "p100"):
        with pytest.raises(ValueError):
            quantile_weight(bad)
