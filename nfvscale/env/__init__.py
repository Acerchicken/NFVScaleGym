"""Môi trường Gymnasium và lớp episode dùng chung."""
from nfvscale.env.episode import DayData, EpisodeRun, ScenarioData


def __getattr__(name):
    # gymnasium chỉ cần khi dùng môi trường, không cần cho evaluate các baseline
    if name in ("NFVScaleEnv", "RewardWeights"):
        from nfvscale.env import gym_env
        return getattr(gym_env, name)
    raise AttributeError(name)


__all__ = ["DayData", "EpisodeRun", "ScenarioData", "NFVScaleEnv", "RewardWeights"]
