"""Vector quan sát và reward của bài toán, dùng chung cho môi trường Gym (lúc train RL) và RLPolicy (lúc evaluate).

Để ở một chỗ để chắc chắn agent lúc đánh giá nhìn thấy đúng thứ nó đã nhìn lúc train.

Quan sát (mọi lượng tải chia cho mu để thành "số instance tương đương", rồi chia tiếp cho c_max):
  tải 6 bước gần nhất | số instance đang phục vụ, đang khởi động | utilization, V, packet loss của bước trước |
  calendar: sin/cos giờ trong ngày, sin/cos thứ trong tuần (bật/tắt) | P50, P90 dự báo H bước tới (bật/tắt)
Action (ObsConfig.action):
  delta   Discrete(5): thêm -2, -1, 0, +1, +2 instance so với hiện có
  margin  Discrete(7): chọn hệ số an toàn m trong MARGINS; số instance đặt là
          c = trần( m x L x b / (mu x rho_SLA) )
          L là tải tham chiếu: P90 dự báo lớn nhất từ bây giờ tới lúc instance mới kịp khởi động (nếu có dự báo),
          hoặc tải lớn nhất 3 bước gần nhất (không có dự báo); b là hệ số đỉnh trong bước (IntraStep.burst).
          m = 1 với dự báo là đúng luật fcast:<model>, nên agent chỉ phải học khi nào cẩn thận hơn hay mạnh dạn hơn.
          Ví dụ L = 20.000 pps, b = 1, m = 1,25, mu x rho_SLA = 2.746: c = trần(9,1) = 10 instance.
          Khác delta, một bước đổi được bao nhiêu instance cũng được (institution lớn có lúc cần đổi 10 instance).
Reward (CT13): r = -[w_v x V + w_c x c / c_norm + w_s x |a|]
  V       tỉ lệ phút vi phạm SLA trong bước (0..1)
  c       số instance bị tính tiền trong bước (kể cả đang khởi động, đang rút)
  c_norm  c_max của institution (mặc định, bản đầu của CT13), hoặc một hằng số c_ref chung cho mọi institution
  |a|     số instance thực sự thêm hoặc bớt (sau khi cắt về [c_min, c_max])
  Ví dụ V = 0,2; c = 10; c_max = 40; a = +1, weight 10; 1; 0,05: r = -(2 + 0,25 + 0,05) = -2,30.
  Với c_norm = c_max, "giá" một phút vi phạm khác nhau giữa các institution: tránh 1 phút vi phạm (w_v x 0,1 = 1)
  đáng c_max bước-instance, tức 25 bước-instance (4,2 instance-hours) khi c_max = 25 nhưng chỉ 0,5 instance-hours khi
  c_max = 3. c_ref chung (ví dụ 10) làm giá đó như nhau ở mọi nơi (1,7 instance-hours), đúng với cách bảng kết quả
  cộng instance-hours của mọi institution.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

ACTIONS = np.array([-2, -1, 0, 1, 2])                    # action "delta": action i thêm ACTIONS[i] instance
MARGINS = np.array([0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0])  # action "margin": action i chọn hệ số an toàn MARGINS[i]
ACTION_MODES = ("delta", "margin")
N_RECENT = 6
N_REF = 3          # action margin không có dự báo: tải tham chiếu = tải lớn nhất N_REF bước gần nhất
OBS_LOW, OBS_HIGH = -1.0, 10.0


@dataclass(frozen=True)
class ObsConfig:
    """Agent nhìn thấy gì và quyết định kiểu gì. forecast = tên forecaster (None = không có dự báo),
    horizon = số bước dự báo đưa vào quan sát, action = delta | margin (xem đầu file)."""
    calendar: bool = True
    forecast: str | None = None
    horizon: int = 3
    action: str = "delta"
    memory: bool = False   # thêm 2 số: thay đổi số instance ở bước trước / c_max, số bước từ lần đổi gần nhất / 6
    stabilize: str = ""    # lọc lệnh scale-in như policy "+o1+sm..." (nfvscale/policies/tuned.py), ví dụ "o1"

    def __post_init__(self):
        if self.action not in ACTION_MODES:
            raise ValueError(f"action '{self.action}' không có. Có: {', '.join(ACTION_MODES)}")

    @property
    def size(self) -> int:
        return (N_RECENT + 2 + 3 + (4 if self.calendar else 0) + (2 * self.horizon if self.forecast else 0)
                + (2 if self.memory else 0))

    @property
    def n_actions(self) -> int:
        return len(MARGINS) if self.action == "margin" else len(ACTIONS)

    def as_dict(self) -> dict:
        d = asdict(self)
        # memory, stabilize chỉ ghi khi bật: info.json của model cũ giữ nguyên
        if not d["memory"]:
            d.pop("memory")
        if not d["stabilize"]:
            d.pop("stabilize")
        return d


@dataclass
class RewardWeights:
    w_v: float = 10.0
    w_c: float = 1.0
    w_s: float = 0.05
    c_ref: float | None = None    # None: chia chi phí cho c_max của từng institution; số: chia cho hằng số chung

    def cost_norm(self, c_max: int) -> float:
        return float(self.c_ref) if self.c_ref else float(c_max)

    def as_dict(self) -> dict:
        return asdict(self)


def observe(run, cfg: ObsConfig, forecaster=None) -> np.ndarray:
    """Vector quan sát ở đầu bước run.t (trước khi quyết định)."""
    p = run.scn.profile
    c_max, mu = run.data.series.c_max, p.capacity
    t = run.t
    recent = run.data.window(t - N_RECENT, t) / mu / c_max
    last = run.results[-1] if run.results else None
    parts = [recent, [run.sim.ready / c_max, len(run.sim.pending) / c_max],
             [min(last.rho, 2.0) if last else 0.0, last.V if last else 0.0, last.drop if last else 0.0]]
    if cfg.calendar:
        ts = run.data.day + np.timedelta64(int(min(t, run.data.steps - 1) * run.scn.step_s), "s")
        h = (ts.hour * 3600 + ts.minute * 60) / 86400.0
        wd = ts.day_of_week / 7.0
        parts.append([np.sin(2 * np.pi * h), np.cos(2 * np.pi * h), np.sin(2 * np.pi * wd), np.cos(2 * np.pi * wd)])
    if cfg.forecast:
        p50, p90 = forecaster.predict(run, cfg.horizon)
        parts += [np.asarray(p50) / mu / c_max, np.asarray(p90) / mu / c_max]
    if cfg.memory:
        parts.append(last_change_features(run, c_max))
    x = np.concatenate([np.asarray(v, dtype=float).ravel() for v in parts])
    return np.clip(np.nan_to_num(x, nan=0.0, posinf=OBS_HIGH), OBS_LOW, OBS_HIGH).astype(np.float32)


def last_change_features(run, c_max: int) -> list[float]:
    """Hành động trước (như Chai 2018): thay đổi số instance ở bước vừa rồi / c_max, và số bước kể từ lần đổi
    gần nhất / 6 (tối đa 1). Ví dụ vừa thêm 2 instance, c_max = 10: [0,2; 0]."""
    prov = [run.c_initial] + [r.target for r in run.results]
    last = (prov[-1] - prov[-2]) / c_max if len(prov) >= 2 else 0.0
    since = 0
    for a, b in zip(prov[::-1][:-1], prov[::-1][1:]):
        if a != b:
            break
        since += 1
    return [float(last), min(since, 6) / 6.0]


class ActionMap:
    """Đổi action của agent (một số nguyên) thành tổng số instance muốn có. Môi trường Gym và ModelPolicy dùng
    chung, nên lúc train và lúc evaluate một action có cùng nghĩa. Gọi reset(run) đầu mỗi ngày."""

    def __init__(self, cfg: ObsConfig, forecaster=None):
        self.cfg, self.f = cfg, forecaster
        self.lead, self.burst = 0, 1.0
        self.filter = None
        if cfg.stabilize:
            from nfvscale.policies.tuned import ScaleInFilter, parse_mods
            self.filter = ScaleInFilter(parse_mods(cfg.stabilize), forecaster)

    def reset(self, run) -> None:
        from nfvscale.env.episode import lead_steps
        self.lead, self.burst = lead_steps(run.scn), run.intra.burst()
        if self.filter is not None:
            self.filter.reset(run)

    def reference_load(self, run) -> float:
        """L của action margin (gói/giây)."""
        if self.f is not None:
            _, p90 = self.f.predict(run, self.lead + 1)
            p90 = np.asarray(p90, dtype=float)
            if np.isfinite(p90).any():
                return float(np.nanmax(p90))
        recent = run.data.window(run.t - N_REF, run.t)
        return float(np.nanmax(recent)) if np.isfinite(recent).any() else 0.0

    def target(self, run, action: int) -> int:
        want = self._raw_target(run, action)
        return self.filter.apply(run, want) if self.filter is not None else want

    def _raw_target(self, run, action: int) -> int:
        a = int(action)
        if self.cfg.action == "delta":
            return int(run.sim.c_total + ACTIONS[a])
        from nfvscale.sim import queueing as Q
        p = run.scn.profile
        load = max(0.0, MARGINS[a] * self.reference_load(run) * self.burst)
        return int(Q.c_need(load, p.capacity, p.rho_sla))


def step_reward(r, prev_total: int, c_max: int, step_s: int, w: RewardWeights) -> float:
    """Reward của một bước (CT13). r là StepResult, prev_total là tổng số instance trước lệnh."""
    billed = r.inst_hours * 3600.0 / step_s
    return -(w.w_v * r.V + w.w_c * billed / w.cost_norm(c_max) + w.w_s * abs(r.target - prev_total))


def episode_reward(run, w: RewardWeights) -> float:
    """Tổng reward của một ngày đã chạy xong (dùng để chấm checkpoint trên val set)."""
    c_max, step_s = run.data.series.c_max, run.scn.step_s
    prev = [run.c_initial] + [r.target for r in run.results[:-1]]
    return float(sum(step_reward(r, p, c_max, step_s, w) for r, p in zip(run.results, prev)))
