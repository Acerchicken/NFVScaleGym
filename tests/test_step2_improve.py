"""Giai đoạn A-B của kế hoạch cải thiện bước 2: chỉ số ổn định, chẩn đoán vi phạm, tùy chọn policy."""
import numpy as np
import pytest

from nfvscale.eval.stability import changes, jitter, n_osc, timeshare
from nfvscale.policies.modifiers import parse_mods


def test_n_osc_counts_quick_reversals_only():
    # 4 -> 6 -> 6 -> 4: +2 ở bước 0, -2 ở bước 2, cách 2 bước <= 3: một lần dao động
    assert n_osc(np.array([6, 6, 4]), c0=4) == 1
    # đổi chiều nhưng cách 5 bước: không tính
    assert n_osc(np.array([6, 6, 6, 6, 6, 4]), c0=4) == 0
    # cùng chiều: không tính
    assert n_osc(np.array([5, 6, 7]), c0=4) == 0
    assert n_osc(np.array([4, 4]), c0=4) == 0


def test_jitter_sign():
    need = np.array([1, 2, 2, 2, 1])           # nhu cầu đổi 2 lần
    assert jitter(np.array([1, 2, 1, 2, 1]), need, c0=1) == 2   # đổi 4 lần: dao động
    assert jitter(np.array([2, 2, 2, 2, 2]), need, c0=1) == -1  # đổi 1 lần: chậm
    assert list(changes(np.array([2, 2, 1]), 1)) == [1, 0, -1]


def test_timeshare():
    tu, to = timeshare(np.array([1, 2, 3, 3]), np.array([2, 2, 2, 3]))
    assert tu == 0.25 and to == 0.25


def test_parse_mods():
    assert parse_mods("aci0.02+o1+b75") == {"aci": 0.02, "o1": None, "b": 75.0}
    with pytest.raises(ValueError):
        parse_mods("xyz")
    with pytest.raises(ValueError):
        parse_mods("b")


def test_violation_causes_add_up(tmp_path):
    """Năm phần nguyên nhân cộng lại đúng bằng V của ngày."""
    from nfvscale.env.episode import EpisodeRun, ScenarioData
    from nfvscale.eval.stability import causes
    from nfvscale.policies import make_policy
    from nfvscale.scenario import load_scenario
    try:
        scn = load_scenario("A_fw_cesnet")
        data = ScenarioData(scn, "train")
    except FileNotFoundError:
        pytest.skip("chưa có dữ liệu đã prepare")
    dd = data.days("val")[0]
    for spec in ["hpa", "threshold", "hpa+cd+sm"]:
        run = EpisodeRun(scn, dd, scn.make_intrastep(), seed=0)
        pol = make_policy(spec)
        pol.reset(run)
        while not run.done:
            run.step(target=pol.act(run))
        c = causes(run.results, run.c_initial, dd.series.c_max)
        V = np.mean([r.V for r in run.results])
        assert sum(c.values()) == pytest.approx(V, abs=1e-12)
