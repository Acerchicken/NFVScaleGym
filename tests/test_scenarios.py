"""File cấu hình kịch bản đọc được và nhất quán."""
from pathlib import Path

import pandas as pd
import yaml

from nfvscale.profiles import available_profiles

SCEN = Path(__file__).resolve().parent.parent / "configs" / "scenarios"


def _load(name):
    return yaml.safe_load((SCEN / f"{name}.yaml").read_text(encoding="utf-8"))


def test_main_scenario():
    a = _load("A_fw_cesnet")
    assert a["vnf"] in available_profiles()
    tr, un = a["series"]["train"], a["series"]["unseen"]
    assert len(tr) + len(un) == 26 and not set(tr) & set(un) and len(set(tr)) == len(tr)
    s = {k: [pd.Timestamp(x) for x in v] for k, v in a["split"].items()}
    assert s["train"][1] == s["val"][0] and s["val"][1] == s["test"][0]
    assert (s["train"][1] - s["train"][0]).days == 28 * 7
    assert (s["val"][1] - s["val"][0]).days == 4 * 7


def test_t2micro_check_is_subset():
    a, b = _load("A_fw_cesnet"), _load("A_t2micro_check")
    assert b["vnf"] in available_profiles()
    assert len(b["series"]["train"]) == 7
    assert set(b["series"]["train"]) <= set(a["series"]["train"]) | set(a["series"]["unseen"])
    assert b["split"] == a["split"]
