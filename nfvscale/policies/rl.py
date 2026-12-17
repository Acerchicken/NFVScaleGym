"""Policy RL đã train, dùng được trong lệnh evaluate như mọi baseline (ppo:base, ppo:fcast:tft_q, dqn, ...).

Mỗi seed của evaluate dùng model train với cùng seed (seed 0 dùng runs/.../seed0). Nếu seed đó chưa train thì
dùng lần lượt các seed đã có. Như vậy 5 seed evaluate trên 5 model train riêng cho ra độ lệch giữa các lần train,
là thứ kiểm định Welch (CT16) cần.
"""
from __future__ import annotations

import json

from nfvscale.env.observation import ActionMap, ObsConfig, observe
from nfvscale.forecast import make_forecaster
from nfvscale.policies.base import Policy
from nfvscale.rl.config import algo_class
from nfvscale.rl.spec import RLSpec


class ModelPolicy(Policy):
    """Bọc một model Stable-Baselines3 đang có trong bộ nhớ: nhìn quan sát, chọn action chắc chắn nhất, đổi action
    thành số instance theo đúng cách của môi trường lúc train (ActionMap)."""

    def __init__(self, model, obs_cfg: ObsConfig, forecaster=None, name: str = "rl"):
        self.model, self.cfg, self.f, self.name = model, obs_cfg, forecaster, name
        self.amap = ActionMap(obs_cfg, forecaster)
        self.last_action: int | None = None   # action vừa chọn, để demo hiển thị

    def reset(self, run):
        self.amap.reset(run)

    def act(self, run):
        a, _ = self.model.predict(observe(run, self.cfg, self.f), deterministic=True)
        self.last_action = int(a)
        return self.amap.target(run, self.last_action)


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
    def current(self) -> ModelPolicy | None:
        """Model của seed đang chạy."""
        return self._current

    def use_forecaster(self, forecaster) -> None:
        """Thay forecaster mặc định (đọc cache), dùng cho demo. Gọi trước reset."""
        self._forecaster = forecaster
        self._loaded.clear()

    @property
    def forecaster(self):
        return self._forecaster
