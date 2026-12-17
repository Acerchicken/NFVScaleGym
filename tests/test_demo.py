"""Lệnh demo: phiên demo khớp evaluate khi không bơm tải, TFT thấy tải bơm thêm, server trả lời đúng."""
import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from nfvscale.cli import main
from nfvscale.env.episode import ScenarioData
from nfvscale.eval.run import run_episode
from nfvscale.policies import make_policy
from nfvscale.scenario import load_scenario
from test_phase4_env import fake_scn  # noqa: F401


@pytest.fixture
def scn(fake_scn, env_dirs, monkeypatch):
    pytest.importorskip("pytorch_forecasting")
    monkeypatch.setenv("NFV_RUNS", str(env_dirs / "runs"))
    assert main(["forecast-train", "--scenario", fake_scn, "--model", "tft_q", "--epochs", "1", "--batches", "2",
                 "--batch-size", "16"]) == 0
    main(["forecast-bench", "--scenario", fake_scn, "--models", "tft_q"])
    return load_scenario(fake_scn)


def test_demo_session_and_server(scn):
    from nfvscale.demo.server import make_server
    from nfvscale.demo.session import DemoSession

    sid, day = scn.train_series[0], str(scn.split["val"][0].date())
    s = DemoSession(scn, sid, day, ("hpa", "fcast:tft_q"), start_hour=1)
    assert s.t == 6 and len(s.history) == 6
    while not s.done:
        s.step()
    dd = ScenarioData(scn).day(sid, day)
    for name, run in zip(s.policies, s.runs):   # không bơm tải: trùng evaluate (dự báo đọc từ cache)
        ref = run_episode(scn, dd, make_policy(name), scn.make_intrastep(), 0)
        assert [r.target for r in run.results] == [r.target for r in ref.results]

    s.reset()
    before = s.live.quantiles(s.runs[0]).copy()
    real = s._real_day.lam[s.t]
    st = s.step(3.0)
    assert np.isclose(st["lam"], 3 * real) and np.isclose(s._real_day.lam[6], real)   # dữ liệu gốc không đổi
    assert np.allclose(st["forecast"]["p50"], before[:, 1])     # dự báo của bước này có trước khi bơm
    after = s.live.quantiles(s.runs[0]).copy()
    s.reset()
    s.step(1.0)
    assert not np.allclose(after, s.live.quantiles(s.runs[0]))  # bước sau TFT đã thấy tải bơm thêm

    srv = make_server(s, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        assert "Co giãn VNF" in urllib.request.urlopen(url + "/").read().decode("utf-8")
        r = json.load(urllib.request.urlopen(url + "/api/step", data=b'{"mult": 2}'))
        assert r["t"] == 7 and r["mult"] == 2 and len(r["lanes"]) == 2
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(url + "/api/step", data=b"khong phai json")
        assert len(json.load(urllib.request.urlopen(url + "/api/info"))["history"]) == 8   # tải lại trang vẫn đủ
        assert len(json.load(urllib.request.urlopen(url + "/api/reset", data=b"{}"))["history"]) == 6
    finally:
        srv.shutdown()
        srv.server_close()


def test_demo_change_series_and_methods(scn, fake_scn):
    """Đổi institution (cả unseen) và phương pháp; PPO-Lag-Margin dùng TFT tính trực tiếp, trùng evaluate."""
    from nfvscale.demo.session import DemoSession, size_group

    lag, day = "ppo_lag:fcast:tft_q@margin", str(scn.split["val"][0].date())
    assert lag not in DemoSession(scn, scn.train_series[0], day, ("hpa", "static"), 1).methods   # chưa train thì không có
    main(["forecast-bench", "--scenario", fake_scn, "--models", "tft_q", "--split", "train"])   # train PPO cần cache này
    main(["train", "--scenario", fake_scn, "--spec", lag, "--action", "margin", "--timesteps", "400", "--eval-every", "400", "--val-days", "1"])
    s = DemoSession(scn, scn.train_series[0], day, ("hpa", "static"), start_hour=1)
    sid = scn.unseen_series[0]
    s.configure(sid, (lag + "+db", lag))
    assert s.info()["series"] == sid and len(s.history) == 6
    inst = s.info()["institutions"]
    assert {x["id"] for x in inst} == set(scn.all_series) and [x["id"] for x in inst if x["unseen"]] == scn.unseen_series
    assert [size_group(p) for p in (3, 4, 12, 15)] == ["small", "medium", "medium", "large"]
    while not s.done:
        st = s.step()
    assert st["lanes"][1]["reason"]["kind"] == "margin" and st["lanes"][1]["reason"]["load"] > 0
    dd = ScenarioData(scn, "all").day(sid, day)
    ref = run_episode(scn, dd, make_policy(lag), scn.make_intrastep(), 0)
    assert [r.target for r in s.runs[1].results] == [r.target for r in ref.results]
    for bad in ((sid, ("hpa", "khong-co")), ("khong-co", ("hpa", "static")), (sid, ())):
        with pytest.raises(ValueError):
            s.configure(*bad)
    assert s.info()["series"] == sid   # chọn sai thì phiên đang chạy giữ nguyên


def test_demo_add_method_keeps_time_and_load(scn):
    """Thêm phương pháp giữa chừng: giữ bước và tải đã bơm, các phương pháp cũ ra kết quả y như trước."""
    from nfvscale.demo.session import DemoSession

    sid, day = scn.train_series[0], str(scn.split["val"][0].date())
    s = DemoSession(scn, sid, day, ("hpa", "fcast:tft_q"), start_hour=1)
    for m in (1.0, 2.5, 2.5, 1.0):
        s.step(m)
    old = s.history
    s.configure(sid, ("hpa", "fcast:tft_q", "static"))
    assert len(s.history) == len(old) == 10 and len(s.history[-1]["lanes"]) == 3
    for a, b in zip(old, s.history):
        assert a["lam"] == b["lam"] and a["forecast"] == b["forecast"] and a["lanes"] == b["lanes"][:2]
    s.configure(sid, ("static",))
    assert len(s.history) == 10 and len(s.history[-1]["lanes"]) == 1


def test_demo_change_day(scn, fake_scn):
    """Đổi ngày: về giờ bắt đầu, khớp evaluate của ngày mới; ngày sai thì phiên đang chạy giữ nguyên."""
    from nfvscale.demo.session import DemoSession

    main(["forecast-bench", "--scenario", fake_scn, "--models", "tft_q", "--split", "test"])   # cache để evaluate đối chiếu
    sid, day = scn.train_series[0], str(scn.split["val"][0].date())
    s = DemoSession(scn, sid, day, ("hpa", "fcast:tft_q"), start_hour=1)
    s.step(3.0)
    days = s.info()["days"]
    new = next(d for d in days if d != day)
    assert day in days and set(days) - {day} <= {str(d.day.date()) for d in ScenarioData(scn).days("test")}
    s.configure(sid, s.policies, new)
    assert s.info()["day"] == new and len(s.history) == 6 and {h["mult"] for h in s.history} == {1.0}
    while not s.done:
        s.step()
    dd = ScenarioData(scn).day(sid, new)
    for name, run in zip(s.policies, s.runs):
        ref = run_episode(scn, dd, make_policy(name), scn.make_intrastep(), 0)
        assert [r.target for r in run.results] == [r.target for r in ref.results]
    last = str(ScenarioData(scn).days("test")[-1].day.date())   # ngày cuối dữ liệu: TFT thiếu 1 giờ phía sau
    assert last not in days
    for bad in ("1999-01-01", "khong-phai-ngay", last):
        with pytest.raises(ValueError):
            s.configure(sid, s.policies, bad)
    assert s.info()["day"] == new and s.done
