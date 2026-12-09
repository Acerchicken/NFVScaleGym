"""Policy RL đã train, dùng được trong lệnh evaluate như mọi baseline (ppo:base, ppo:fcast:tft_q, dqn, ...).

Mỗi seed của evaluate dùng model train với cùng seed (seed 0 dùng runs/.../seed0). Nếu seed đó chưa train thì
dùng lần lượt các seed đã có. Như vậy 5 seed evaluate trên 5 model train riêng cho ra độ lệch giữa các lần train,
là thứ kiểm định Welch (CT16) cần.
"""
from __future__ import annotations

import json

from nfvscale.env.observation import ActionMap, ObsConfig, observe
from nfvscale.policies.baselines import Policy
from nfvscale.rl.spec import RLSpec


def algo_class(name: str):
    import torch
    from stable_baselines3 import A2C, DQN, PPO
    torch.set_num_threads(1)  # mạng nhỏ: 1 luồng nhanh hơn nhiều luồng tranh nhau (xem train.train_one)
    return {"ppo": PPO, "dqn": DQN, "a2c": A2C}[name]


class ModelPolicy(Policy):
    """Bọc một model Stable-Baselines3 đang có trong bộ nhớ: nhìn quan sát, chọn action chắc chắn nhất, đổi action
    thành số instance theo đúng cách của môi trường lúc train (ActionMap)."""

    def __init__(self, model, obs_cfg: ObsConfig, forecaster=None, name: str = "rl"):
        self.model, self.cfg, self.f, self.name = model, obs_cfg, forecaster, name
        self.amap = ActionMap(obs_cfg, forecaster)

    def reset(self, run):
        self.amap.reset(run)

    def act(self, run):
        a, _ = self.model.predict(observe(run, self.cfg, self.f), deterministic=True)
        return self.amap.target(run, int(a))


class RLPolicy(Policy):
    """Nạp model đã train từ runs/rl/<scenario>/<spec>/seed<k>/model_best.zip theo seed của episode."""

    def __init__(self, spec: str):
        self.spec = RLSpec.parse(spec)
        self.name = spec
        self._loaded: dict[int, ModelPolicy] = {}
        self._forecaster = None
        self._current: ModelPolicy | None = None

    def _for_seed(self, scn_name: str, seed: int) -> ModelPolicy:
        seeds = self.spec.trained_seeds(scn_name)
        if not seeds:
            raise FileNotFoundError(f"Chưa train {self.spec}. Chạy: python -m nfvscale train --scenario {scn_name} "
                                    f"--spec {self.spec}")
        k = seed if seed in seeds else seeds[seed % len(seeds)]
        if k not in self._loaded:
            d = self.spec.seed_dir(scn_name, k)
            info = json.loads((d / "train_info.json").read_text(encoding="utf-8"))
            cfg = ObsConfig(**info["obs"])
            if cfg.forecast and self._forecaster is None:
                from nfvscale.forecast import make_forecaster
                self._forecaster = make_forecaster(cfg.forecast)
            model = algo_class(self.spec.sb3_algo).load(d / "model_best.zip", device="cpu")
            self._loaded[k] = ModelPolicy(model, cfg, self._forecaster, self.name)
        return self._loaded[k]

    def reset(self, run):
        self._current = self._for_seed(run.scn.name, run.seed)
        self._current.reset(run)

    def act(self, run):
        return self._current.act(run)

    @property
    def forecaster(self):
        return self._forecaster

