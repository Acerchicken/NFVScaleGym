"""Môi trường Gymnasium và lớp episode dùng chung."""
from nfvscale.env.episode import DayData, EpisodeRun, ScenarioData
from nfvscale.env.observation import ACTIONS, MARGINS, ObsConfig, RewardWeights, observe


def __getattr__(name):
    # gymnasium chỉ cần khi dùng môi trường, không cần cho evaluate các baseline
    if name == "NFVScaleEnv":
        from nfvscale.env.gym_env import NFVScaleEnv
        return NFVScaleEnv
    raise AttributeError(name)


__all__ = ["DayData", "EpisodeRun", "ScenarioData", "NFVScaleEnv", "RewardWeights", "ObsConfig", "ACTIONS", "MARGINS", "observe"]
