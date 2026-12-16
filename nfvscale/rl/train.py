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
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from nfvscale.env.episode import ScenarioData
from nfvscale.env.observation import ObsConfig, RewardWeights, episode_reward
from nfvscale.eval.run import episode_row, run_episode
from nfvscale.rl.spec import RLSpec
from nfvscale.scenario import Scenario
from nfvscale.stamp import stamp

# Tham số của từng thuật toán (gần mặc định của Stable-Baselines3). PPO: mỗi rollout 576 bước x 4 môi trường
# = 16 ngày, chia batch 288 bước (2 ngày).
HYPER = {
    "ppo": dict(n_steps=576, batch_size=288, n_epochs=10, learning_rate=3e-4, gamma=0.99, gae_lambda=0.95,
                clip_range=0.2, ent_coef=0.01, policy_kwargs=dict(net_arch=[64, 64])),
    "a2c": dict(n_steps=16, learning_rate=7e-4, gamma=0.99, gae_lambda=1.0, ent_coef=0.01,
                policy_kwargs=dict(net_arch=[64, 64])),
    "dqn": dict(buffer_size=200_000, learning_starts=10_000, batch_size=128, learning_rate=1e-4, gamma=0.99,
                train_freq=4, target_update_interval=2_000, exploration_fraction=0.2, exploration_final_eps=0.02,
                policy_kwargs=dict(net_arch=[64, 64])),
}
CONVERGE_TOL = 0.05   # "đi ngang": reward trung bình 10 % episode cuối lệch 10 % trước đó không quá 5 %


@dataclass
class TrainConfig:
    timesteps: int = 500_000
    n_envs: int = 4
    eval_every: int = 25_000
    val_days: int = 3                 # số ngày val mỗi institution dùng để chọn checkpoint
    calendar: bool = True
    horizon: int = 3                  # số bước dự báo đưa vào quan sát
    action: str = "delta"            # delta (thêm -2..+2) | margin (chọn hệ số an toàn), xem env/observation.py
    memory: bool = False              # thêm hành động trước vào quan sát (ObsConfig.memory)
    stabilize: str = ""               # lọc scale-in khi train và evaluate, ví dụ "o1" (ObsConfig.stabilize)
    weights: RewardWeights = field(default_factory=RewardWeights)
    v_max: float = 0.01               # ppo_lag: tỉ lệ vi phạm cho phép
    eta: float = 50.0                 # ppo_lag: tốc độ cập nhật beta
    quick: bool = False

    @classmethod
    def make(cls, quick: bool = False, **kw) -> TrainConfig:
        """quick: 20.000 bước, chấm val mỗi 5.000 bước trên 1 ngày mỗi institution (vài phút, chỉ để thử)."""
        base = cls(timesteps=20_000, eval_every=5_000, val_days=1, quick=True) if quick else cls()
        return replace(base, **{k: v for k, v in kw.items() if v is not None})

    def as_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------- chấm trên val
@dataclass
class ValResult:
    violation: float
    inst_hours: float
    reward: float

    def score(self, lagrangian: bool, v_max: float) -> tuple:
        """Điểm để chọn checkpoint (lớn hơn là tốt hơn). Thường: reward. ppo_lag: trong các checkpoint có
        V ≤ V_max thì lấy cái rẻ nhất; chưa có cái nào đạt thì lấy cái vi phạm ít nhất."""
        if not lagrangian:
            return (self.reward,)
        ok = self.violation <= v_max
        return (ok, -self.inst_hours if ok else -self.violation)


def val_days(data: ScenarioData, per_series: int) -> list:
    """per_series ngày của val set cho mỗi institution, rải đều trong tập (cố định, để mọi checkpoint chấm như nhau)."""
    by_sid: dict[str, list] = {}
    for d in data.days("val"):
        by_sid.setdefault(d.series.series_id, []).append(d)
    out = []
    for days in by_sid.values():
        idx = np.unique(np.linspace(0, len(days) - 1, per_series).round().astype(int))
        out += [days[i] for i in idx]
    return out


def score_policy(scn: Scenario, days: list, policy, weights: RewardWeights, seed: int = 0, intra=None) -> ValResult:
    intra = intra or scn.make_intrastep()
    rows, rewards = [], []
    for dd in days:
        run = run_episode(scn, dd, policy, intra, seed)
        rows.append(episode_row(run, policy.name, seed))
        rewards.append(episode_reward(run, weights))
    df = pd.DataFrame(rows)
    return ValResult(float(df["violation_rate"].mean()), float(df["inst_hours"].mean()), float(np.mean(rewards)))


def converged(rewards: np.ndarray) -> dict:
    """Điều kiện hội tụ (bước 6): reward episode tăng rồi đi ngang.
    tăng:      trung bình 20 % episode cuối > trung bình 20 % episode đầu
    đi ngang:  trung bình 10 % cuối lệch trung bình 10 % trước đó không quá 5 %"""
    n = len(rewards)
    if n < 20:
        return {"converged": False, "reason": f"quá ít episode ({n})"}
    k = n // 10
    first, last2 = rewards[:2 * k].mean(), rewards[-2 * k:].mean()
    last, prev = rewards[-k:].mean(), rewards[-2 * k:-k].mean()
    rose = last2 > first
    flat = abs(last - prev) <= CONVERGE_TOL * abs(last)
    return {"converged": bool(rose and flat), "rose": bool(rose), "flat": bool(flat),
            "reward_first20": float(first), "reward_last10": float(last), "reward_prev10": float(prev)}


# ---------------------------------------------------------------------------- callback
def _callbacks():
    """Hai callback, tạo trong hàm để chỉ cần stable-baselines3 khi thật sự train."""
    from stable_baselines3.common.callbacks import BaseCallback

    class ValCallback(BaseCallback):
        """Chấm val định kỳ, giữ checkpoint tốt nhất, ghi reward từng episode train."""

        def __init__(self, evaluate, every: int, out: Path, spec: RLSpec, cfg: TrainConfig, log):
            super().__init__()
            self.evaluate, self.every, self.out, self.spec, self.cfg, self.log = evaluate, every, out, spec, cfg, log
            self.next_eval, self.best, self.best_step = every, None, 0
            self.val_rows: list[dict] = []
            self.episodes: list[tuple[int, float]] = []
            self.t0 = time.time()

        def _on_training_start(self) -> None:
            self._validate()   # điểm của policy chưa học gì, làm mốc

        def _on_step(self) -> bool:
            for info in self.locals.get("infos", []):
                if "episode" in info:
                    self.episodes.append((self.num_timesteps, float(info["episode"]["r"])))
            if self.num_timesteps >= self.next_eval:
                self._validate()
                self.next_eval += self.every
            return True

        def _on_training_end(self) -> None:
            if not self.val_rows or self.val_rows[-1]["timesteps"] != self.num_timesteps:
                self._validate()

        def _validate(self) -> None:
            r = self.evaluate(self.model)
            score = r.score(self.spec.lagrangian, self.cfg.v_max)
            better = self.best is None or score > self.best
            if better:
                self.best, self.best_step = score, self.num_timesteps
                self.model.save(self.out / "model_best.zip")
            row = {"timesteps": self.num_timesteps, **asdict(r), "best": better,
                   "seconds": round(time.time() - self.t0)}
            self.val_rows.append(row)
            for k, v in asdict(r).items():
                self.logger.record(f"val/{k}", v)
            self.logger.dump(self.num_timesteps)
            self.log(f"    {self.num_timesteps:>9,} bước  val: V {r.violation:6.2%}  {r.inst_hours:7.2f} instance-hours"
                     f"  reward {r.reward:8.2f}{'  (tốt nhất)' if better else ''}  [{row['seconds']} s]")

    class LagrangeCallback(BaseCallback):
        """ppo_lag: cập nhật weight của V sau mỗi rollout (CT13)."""

        def __init__(self, beta: float, eta: float, v_max: float):
            super().__init__()
            self.beta, self.eta, self.v_max, self._v = beta, eta, v_max, []

        def _on_step(self) -> bool:
            self._v += [info["V"] for info in self.locals.get("infos", []) if "V" in info]
            return True

        def _on_rollout_end(self) -> None:
            if not self._v:
                return
            v_bar = float(np.mean(self._v))
            self.beta = max(0.0, self.beta + self.eta * (v_bar - self.v_max))
            self.training_env.env_method("set_violation_weight", self.beta)
            self.logger.record("lagrange/beta", self.beta)
            self.logger.record("lagrange/V_rollout", v_bar)
            self._v = []

    return ValCallback, LagrangeCallback


# ---------------------------------------------------------------------------- train
def _require_cache(scn: Scenario, model: str | None) -> None:
    from nfvscale.forecast.registry import ALL_MODELS
    from nfvscale.forecast.runtime import cache_path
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
    from nfvscale.forecast import make_forecaster
    from nfvscale.policies.rl import ModelPolicy, algo_class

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

    ValCallback, LagrangeCallback = _callbacks()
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


def write_reference(scn: Scenario, spec: RLSpec, cfg: TrainConfig) -> dict:
    """Điểm của threshold và hpa trên đúng tập ngày val dùng để chọn checkpoint."""
    from nfvscale.policies import make_policy
    data = ScenarioData(scn, "train")
    days = val_days(data, cfg.val_days)
    ref = {}
    for name in ("threshold", "hpa"):
        ref[name] = asdict(score_policy(scn, days, make_policy(name), cfg.weights))
    ref["val_days"] = len(days)
    (spec.run_dir(scn.name) / "reference.json").write_text(json.dumps(ref, indent=1), encoding="utf-8")
    return ref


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
