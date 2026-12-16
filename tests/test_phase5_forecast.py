"""Bước 5: calendar feature, forecaster đơn giản, forecast-bench và cache, policy fcast, TFT/LSTM (bản tí hon)."""
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nfvscale.cli import main
from nfvscale.forecast.features import build_frame, calendar, czech_holidays, easter
from nfvscale.forecast.registry import DAY, WEEK
from nfvscale.forecast.simple_common import point_forecast
from nfvscale.scenario import load_scenario
from test_phase4_env import fake_scn  # noqa: F401  (dùng lại scenario giả của bước 4)

SIMPLE = ["naive", "season_day", "season_week", "holt_winters"]


def test_easter_and_czech_holidays():
    assert easter(2023) == dt.date(2023, 4, 9) and easter(2024) == dt.date(2024, 3, 31)
    hol = czech_holidays([2024])
    # Thứ Sáu Tuần Thánh, Thứ Hai Phục sinh, Đêm Giáng sinh, Ngày Quốc khánh 28/10
    assert {dt.date(2024, 3, 29), dt.date(2024, 4, 1), dt.date(2024, 12, 24), dt.date(2024, 10, 28)} <= hol
    assert dt.date(2024, 4, 2) not in hol and len(hol) == 13


def test_calendar_uses_prague_time():
    # 23:30 UTC ngày 31/12 là 00:30 ngày 1/1 ở Praha (UTC+1): đã là ngày lễ, giờ gần nửa đêm
    c = calendar(pd.DatetimeIndex(["2023-12-31 23:30", "2024-07-10 10:00"], tz="UTC"))
    assert c["holiday"].tolist() == [1.0, 0.0] and c["school_break"].tolist() == [1.0, 1.0]
    assert c["hour_cos"].iloc[0] > 0.99          # 00:30 nằm sát 00:00 trên vòng tròn giờ
    assert c["hour_cos"].iloc[1] < -0.99         # 12:00 giờ hè Praha (UTC+2): phía đối diện


def test_simple_forecasters_use_only_the_past():
    rng = np.random.default_rng(0)
    Y = rng.uniform(1, 2, (2, 3 * WEEK))
    H = 6
    F = point_forecast("naive", Y, H)
    assert np.allclose(F[:, 100, :], Y[:, 99, None])            # mọi horizon = bước ngay trước origin
    F = point_forecast("season_day", Y, H)
    assert np.allclose(F[:, 500, 3], Y[:, 500 + 3 - DAY])        # bước 503 lấy đúng cùng giờ hôm qua
    F = point_forecast("season_week", Y, H)
    assert np.allclose(F[:, 2000, 5], Y[:, 2005 - WEEK])
    # Holt-Winters: đổi tải từ origin trở đi không được làm đổi dự báo tại origin
    Y2 = Y.copy()
    Y2[:, 1500:] *= 10
    a, b = point_forecast("holt_winters", Y, H), point_forecast("holt_winters", Y2, H)
    assert np.allclose(a[:, 1500], b[:, 1500]) and not np.allclose(a[:, 1501], b[:, 1501])


def test_build_frame(fake_scn):
    scn = load_scenario(fake_scn)
    df, scales = build_frame(scn, list(scn.all_series))
    assert set(df["series_id"].astype(str)) == {"inst_0000", "inst_0003", "inst_0002"}
    assert df[["y", "ly", "flows", "hour_sin", "holiday"]].notna().all().all()
    a, b = scn.split["train"]
    tr = df[(df.t >= a) & (df.t < b)]
    assert tr.groupby("series_id", observed=True)["load"].median().div(
        [scales[s]["load"] for s in ["inst_0000", "inst_0002", "inst_0003"]]).round(6).eq(1).all()
    assert np.allclose(df["ly"], np.log1p(df["y"]), atol=1e-5)
    assert set(df["size_class"].astype(str)) <= {"small", "medium", "large"}


def test_bench_cache_and_fcast_policy(fake_scn, capsys):
    assert main(["forecast-bench", "--scenario", fake_scn, "--models", *SIMPLE]) == 0
    out = capsys.readouterr().out
    assert "season_week" in out and "cov90" in out
    scn = load_scenario(fake_scn)
    from nfvscale.forecast.runtime import cache_path, forecast_dir
    res = pd.read_csv(forecast_dir(scn) / "bench_val.csv")
    assert set(res["model"]) == set(SIMPLE) and set(res["series"]) == {"train", "unseen", "all"}
    assert (res["cov90"] > 0.5).all() and (res["MAE"] < 5).all()
    p = pd.read_parquet(cache_path(scn, "season_day", "val"))
    assert list(p.columns) == ["series_id", "t", "h", "p10", "p50", "p90"]
    assert len(p) == 3 * 2 * 144 * 6 and (p["p10"] <= p["p50"]).all() and (p["p50"] <= p["p90"]).all()
    # cache ở đơn vị tải thật (pps): season_day h = 1 lúc 00:00 ngày 19/10 = tải 00:00 ngày 18/10
    df, _ = build_frame(scn, ["inst_0000"])
    t = pd.Timestamp("2023-10-19", tz="UTC")
    want = df.loc[df.t == t - pd.Timedelta(days=1), "load"].item()
    got = p[(p.series_id == "inst_0000") & (p.t == t) & (p.h == 1)]["p50"].item()
    assert got == pytest.approx(want, rel=1e-4)

    # policy fcast đọc cache; mọi bước của val set đều có trong cache nên không phải dùng dự phòng
    from nfvscale.policies import make_policy
    pol = make_policy("fcast:season_day")
    assert main(["evaluate", "--scenario", fake_scn, "--policies", "fcast:season_day", "fcast:holt_winters:p50",
                 "oracle", "--seeds", "1", "--max-days", "1"]) == 0
    ep = pd.read_csv(Path(capsys.readouterr().out.strip().splitlines()[-1].split("compare ")[-1].strip())
                     / "episodes.csv")
    assert set(ep["policy"]) == {"fcast:season_day", "fcast:holt_winters:p50", "oracle"}
    assert ep.groupby("policy")["violation_rate"].mean()["fcast:season_day"] < 0.2

    from nfvscale.env import EpisodeRun, ScenarioData
    data = ScenarioData(scn, "all")
    run = EpisodeRun(scn, data.day("inst_0000", "2023-10-19"), scn.make_intrastep(), seed=0)
    pol.reset(run)
    run.step(target=pol.act(run))
    assert pol.f.misses == 0
    p50, p90 = pol.f.predict(run, 6)
    assert len(p50) == 6 and (p90 >= p50).all()
    with pytest.raises(ValueError):
        make_policy("fcast:")


def test_gym_env_reads_cached_forecast(fake_scn):
    assert main(["forecast-bench", "--scenario", fake_scn, "--models", "season_week"]) == 0
    from nfvscale.env import NFVScaleEnv
    env = NFVScaleEnv(fake_scn, split="val", mode="eval", forecast="season_week", horizon=3)
    obs, _ = env.reset(options={"series": "inst_0000", "day": "2023-10-19", "seed": 0})
    assert obs.shape == (6 + 2 + 3 + 4 + 6,) and np.isfinite(obs).all() and obs[-6:].min() > 0
    for _ in range(10):
        obs, *_ = env.step(2)
    assert env.forecaster.misses == 0
    with pytest.raises(KeyError):
        NFVScaleEnv(fake_scn, forecast="khong_co")


def test_missing_cache_explains_fix(fake_scn):
    from nfvscale.env import NFVScaleEnv
    env = NFVScaleEnv(fake_scn, split="val", mode="eval", forecast="holt_winters")
    with pytest.raises(FileNotFoundError, match="forecast-bench"):
        env.reset(options={"series": "inst_0000", "day": "2023-10-19", "seed": 0})


def test_tft_and_lstm_tiny(fake_scn, env_dirs, monkeypatch, capsys):
    pytest.importorskip("pytorch_forecasting")
    monkeypatch.setenv("NFV_RUNS", str(env_dirs / "runs"))
    for m in ("lstm_q", "tft_q"):
        assert main(["forecast-train", "--scenario", fake_scn, "--model", m, "--epochs", "1", "--batches", "2",
                     "--batch-size", "16"]) == 0
    assert (env_dirs / "runs/forecast/fake_A/tft_q/best.ckpt").exists()
    main(["forecast-bench", "--scenario", fake_scn, "--models", "season_week", "lstm_q", "tft_q"])
    out = capsys.readouterr().out
    assert "MAE của tft_q" in out and "Ghi nhận: " in out
    scn = load_scenario(fake_scn)
    from nfvscale.forecast.runtime import cache_path, forecast_dir
    p = pd.read_parquet(cache_path(scn, "tft_q", "val"))
    assert len(p) == 3 * 2 * 144 * 6 and np.isfinite(p[["p10", "p50", "p90"]]).all().all()
    main(["forecast-explain", "--scenario", fake_scn, "--windows", "64"])
    out = capsys.readouterr().out
    assert "Attention lớn nhất" in out and (forecast_dir(scn) / "tft_q/explain.png").exists()


class _FakeTimesFM:
    """Thay TimesFM thật (không cần tải weight): P50 = điểm cuối của đoạn nhìn lại, P10/P90 = 0,8 và 1,2 lần."""
    def __init__(self):
        self.lengths = []

    def forecast(self, H, inputs):
        last = np.array([x[-1] for x in inputs])
        self.lengths += [len(x) for x in inputs]
        q = np.zeros((len(inputs), H, 10))
        for i, f in enumerate(np.linspace(0.8, 1.2, 9), start=1):
            q[:, :, i] = (last * f)[:, None]
        q[:, :, 0] = q[:, :, 5]
        return q[:, :, 0], q


def test_timesfm_in_bench_same_origins(fake_scn, monkeypatch, capsys):
    import nfvscale.forecast.models.timesfm as F
    fake = _FakeTimesFM()
    monkeypatch.setattr(F, "load_timesfm", lambda context, H, batch_size=64: fake)
    assert main(["forecast-bench", "--scenario", fake_scn, "--models", "season_day", "timesfm",
                 "--every", "6", "--context", "300"]) == 0
    out = capsys.readouterr().out
    assert "timesfm" in out
    scn = load_scenario(fake_scn)
    from nfvscale.forecast.runtime import cache_path, forecast_dir
    res = pd.read_csv(forecast_dir(scn) / "bench_val.csv").set_index(["model", "series"])
    # cả hai model chấm trên cùng số origin: 3 institution x 288 bước / 6 x 6 horizon
    assert res.loc[("timesfm", "all"), "n"] == res.loc[("season_day", "all"), "n"] == 3 * 48 * 6
    assert max(fake.lengths) == 300                          # đúng độ dài nhìn lại
    p = pd.read_parquet(cache_path(scn, "timesfm", "val"))
    df, _ = build_frame(scn, ["inst_0000"])
    t = pd.Timestamp("2023-10-19 01:00", tz="UTC")
    want = df.loc[df.t == t - pd.Timedelta(minutes=10), "load"].item()   # chỉ dùng dữ liệu trước origin
    got = p[(p.series_id == "inst_0000") & (p.t == t) & (p.h == 1)]
    assert got["p50"].item() == pytest.approx(want, rel=1e-4)
    assert got["p90"].item() == pytest.approx(1.2 * want, rel=1e-4)
