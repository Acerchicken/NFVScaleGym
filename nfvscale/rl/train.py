"""Lệnh train: train PPO, DQN, A2C (Stable-Baselines3) hoặc PPO-Lagrangian trên môi trường NFVScaleEnv.

Một lần train (một seed):
  - 4 bản môi trường chạy song song trong cùng tiến trình (DummyVecEnv), mỗi episode là một ngày ngẫu nhiên của
    train set, có domain randomization (xem gym_env.py).
  - Cứ eval_every bước, đem policy hiện tại chạy (không ngẫu nhiên) trên một tập ngày cố định của val set và
    ghi V, instance-hours, reward vào TensorBoard và val_curve.csv. Checkpoint có điểm val tốt nhất được giữ
    làm model_best.zip (chọn checkpoint theo val). model_last.zip là model lúc kết thúc.
  - ppo_lag: sau mỗi rollout cập nhật weight của V theo CT13: beta <- max(0, beta + eta x (V̄ - V_max)),
    V̄ là tỉ lệ vi phạm trung bình của rollout vừa xong. Ví dụ beta = 10, eta = 50, V̄ = 3 %, V_max = 1 %:
    beta mới = 10 + 50 x 0,02 = 11. Vi phạm nhiều thì phạt vi phạm nặng dần lên, ít thì nhẹ dần.

Thư mục runs/rl/<scenario>/<spec>/seed<k>/:
  model_best.zip, model_last.zip   model Stable-Baselines3
  tb/                              log TensorBoard (rollout/ep_rew_mean, val/violation, val/inst_hours, ...)
  val_curve.csv, train_curve.csv   điểm val theo số bước; reward của từng episode train
  train_info.json                  cấu hình, kết quả val tốt nhất, hội tụ hay chưa, commit git
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import replace

import pandas as pd

from nfvscale.env.episode import ScenarioData
from nfvscale.env.observation import ObsConfig
from nfvscale.forecast import make_forecaster
from nfvscale.forecast.registry import ALL_MODELS
from nfvscale.forecast.runtime import cache_path
from nfvscale.policies.rl import ModelPolicy
from nfvscale.rl.config import HYPER, TrainConfig, algo_class
from nfvscale.rl.spec import RLSpec
from nfvscale.rl.validation import converged, score_policy, val_days, write_reference
from nfvscale.scenario import Scenario
from nfvscale.stamp import stamp


# ---------------------------------------------------------------------------- train
def _require_cache(scn: Scenario, model: str | None) -> None:
    if model in ALL_MODELS:
        missing = [s for s in ("train", "val") if not cache_path(scn, model, s).exists()]
        if missing:
            raise FileNotFoundError(
                f"Quan sát fcast:{model} cần cache dự báo của tập {' và '.join(missing)}. Chạy trước: "
                + "; ".join(f"python -m nfvscale forecast-bench --scenario {scn.name} --models {model} --split {s}"
                            for s in missing))


def train_one(scn: Scenario, spec: RLSpec, seed: int, cfg: TrainConfig, log=print, threads: int = 1) -> dict:
    """Train một seed, trả về train_info. threads: số luồng của torch; mạng nhỏ (64 x 64) nên 1 luồng nhanh nhất
    (đo trên máy 4 CPU: 1 luồng khoảng 1.900 bước/giây, để torch tự chọn chỉ còn vài trăm vì các luồng tranh nhau)."""
    import torch
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv

    from nfvscale.env.gym_env import NFVScaleEnv
    from nfvscale.rl.callbacks import LagrangeCallback, ValCallback

    torch.set_num_threads(threads)
    out = spec.seed_dir(scn.name, seed)
    out.mkdir(parents=True, exist_ok=True)
    data = ScenarioData(scn, "train")
    forecaster = make_forecaster(spec.forecast)
    obs_cfg = ObsConfig(cfg.calendar, spec.forecast, cfg.horizon, cfg.action, cfg.memory, cfg.stabilize)

    def make_env():
        env = NFVScaleEnv(scn, split="train", mode="train", calendar=cfg.calendar, forecast=forecaster,
                          horizon=cfg.horizon, action=cfg.action, weights=replace(cfg.weights), data=data,
                          memory=cfg.memory, stabilize=cfg.stabilize)
        return Monitor(env)

    venv = DummyVecEnv([make_env for _ in range(cfg.n_envs)])
    hyper = dict(HYPER[spec.sb3_algo])
    if spec.sb3_algo == "dqn":
        hyper["learning_starts"] = min(hyper["learning_starts"], cfg.timesteps // 10)
    model = algo_class(spec.sb3_algo)("MlpPolicy", venv, seed=seed, device="cpu", verbose=0,
                                      tensorboard_log=str(out / "tb"), **hyper)
    days = val_days(data, cfg.val_days)
    intra = venv.envs[0].unwrapped.intra

    def evaluate(m):
        return score_policy(scn, days, ModelPolicy(m, obs_cfg, forecaster, str(spec)), cfg.weights, intra=intra)

    val_cb = ValCallback(evaluate, cfg.eval_every, out, spec, cfg, log)
    cbs = [val_cb]
    if spec.lagrangian:
        cbs.append(LagrangeCallback(cfg.weights.w_v, cfg.eta, cfg.v_max))
    log(f"  seed {seed}: train {spec} {cfg.timesteps:,} bước, chọn checkpoint trên {len(days)} ngày val")
    t0 = time.time()
    model.learn(total_timesteps=cfg.timesteps, callback=cbs, tb_log_name="run", progress_bar=False)
    secs = time.time() - t0
    model.save(out / "model_last.zip")

    val = pd.DataFrame(val_cb.val_rows)
    val.to_csv(out / "val_curve.csv", index=False)
    ep = pd.DataFrame(val_cb.episodes, columns=["timesteps", "reward"])
    ep.to_csv(out / "train_curve.csv", index=False)
    best = val[val["timesteps"] == val_cb.best_step].iloc[-1]
    info = {
        "spec": str(spec), "algo": spec.algo, "seed": seed, "scenario": scn.name, "obs": obs_cfg.as_dict(),
        "config": cfg.as_dict(), "hyperparameters": {k: v for k, v in hyper.items() if k != "policy_kwargs"},
        "train_seconds": round(secs), "steps_per_second": round(cfg.timesteps / max(secs, 1e-9)),
        "episodes": len(ep), "val_days": len(days),
        "best": {"timesteps": int(best["timesteps"]), "violation": float(best["violation"]),
                 "inst_hours": float(best["inst_hours"]), "reward": float(best["reward"])},
        "convergence": converged(ep["reward"].to_numpy(float)),
        "final_beta": cbs[-1].beta if spec.lagrangian else None,
        **stamp(),
    }
    (out / "train_info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
    return info


def _worker(args):
    scn, spec, seed, cfg = args
    return train_one(scn, spec, seed, cfg, log=lambda m: print(f"[seed {seed}] {m.strip()}", flush=True))


def train(scn: Scenario, spec: str | RLSpec, seeds: list[int], cfg: TrainConfig | None = None, jobs: int = 1,
          log=print) -> dict:
    """Train nhiều seed (song song jobs tiến trình), rồi chấm threshold trên cùng tập val để so (điều kiện đạt)."""
    spec = RLSpec.parse(spec) if isinstance(spec, str) else spec
    cfg = cfg or TrainConfig()
    _require_cache(scn, spec.forecast)
    spec.run_dir(scn.name).mkdir(parents=True, exist_ok=True)
    write_reference(scn, spec, cfg)
    if jobs > 1 and len(seeds) > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(min(jobs, len(seeds)), mp_context=mp.get_context("spawn")) as ex:
            list(ex.map(_worker, [(scn, spec, s, cfg) for s in seeds]))
    else:
        for s in seeds:
            train_one(scn, spec, s, cfg, log)
    return summarize(scn, spec)


# ---------------------------------------------------------------------------- tổng kết
def summarize(scn: Scenario, spec: str | RLSpec) -> dict:
    """Đọc train_info của mọi seed đã train, kiểm tra điều kiện đạt của bước 6:
      - ít nhất 4/5 seed hội tụ (tỉ lệ 80 % nếu số seed khác 5)
      - trên val, trung bình reward của các seed không kém threshold (V và chi phí gộp theo đúng reward)"""
    spec = RLSpec.parse(spec) if isinstance(spec, str) else spec
    d = spec.run_dir(scn.name)
    infos = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(d.glob("seed*/train_info.json"))]
    if not infos:
        raise FileNotFoundError(f"Chưa có lần train nào của {spec} ở {d}")
    rows = pd.DataFrame([{"seed": i["seed"], **i["best"], "converged": i["convergence"]["converged"],
                          "minutes": round(i["train_seconds"] / 60, 1), "quick": i["config"]["quick"]}
                         for i in infos])
    ref_path = d / "reference.json"
    ref = json.loads(ref_path.read_text()) if ref_path.exists() else None
    n, n_ok = len(rows), int(rows["converged"].sum())
    checks = [(n_ok >= math.ceil(0.8 * n), f"{n_ok}/{n} seed hội tụ (cần ít nhất {math.ceil(0.8 * n)})")]
    if ref:
        thr, mean_r = ref["threshold"]["reward"], float(rows["reward"].mean())
        checks.append((mean_r >= thr, f"reward val trung bình {mean_r:.2f} không kém threshold ({thr:.2f})"))
    return {"spec": str(spec), "dir": d, "rows": rows, "reference": ref, "checks": checks}
