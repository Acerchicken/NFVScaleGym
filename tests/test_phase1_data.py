"""Bước 1: đọc dữ liệu qua cesnet-tszoo (file giả cùng định dạng), prepare, validate, explore."""
import json

import numpy as np
import pandas as pd
import pytest

from nfvscale.cli import main
from nfvscale.data import get_adapter, load_processed, tszoo
from nfvscale.data import validate as V
from nfvscale.paths import processed_dir, results_root


def test_download_uses_existing_file(fake_ts24):
    # File đã có thì thư viện không tải lại (không cần mạng).
    path = get_adapter("cesnet_ts24").download()
    assert path.exists() and path.name.endswith("institutions-minutes.h5")


def test_iter_frames_in_chunks(fake_ts24):
    from cesnet_tszoo.datasets import CESNET_TimeSeries24
    ds = tszoo.get_dataset(CESNET_TimeSeries24, source_type="institutions", aggregation="10_minutes")
    ids = tszoo.ts_ids(ds)
    assert ids == [0, 1, 2, 3]
    parts = list(tszoo.iter_frames(ds, ["n_packets"], ids, chunk=2))
    assert len(parts) == 2
    df = pd.concat(parts)
    assert sorted(df["ts_id"].unique()) == ids
    assert len(df) == 4 * fake_ts24["n"]


def test_prepare_ts24(fake_ts24):
    out = get_adapter("cesnet_ts24").prepare()
    df, meta = load_processed("cesnet_ts24")
    assert (out / "series.parquet").exists()
    assert list(df.columns[:3]) == ["series_id", "t", "load"]
    assert meta["n_series"] == 4 and meta["step_s"] == 600 and meta["load_unit"] == "pps"
    s0 = df[df["series_id"] == "inst_0000"]["load"].to_numpy()
    np.testing.assert_allclose(s0, fake_ts24["pps"][0], rtol=1e-9)   # load = n_packets / 600
    s2 = df[df["series_id"] == "inst_0002"]["load"]
    assert s2.isna().sum() == len(fake_ts24["missing"][2])           # ô thiếu giữ là NaN, không lấp 0
    assert df["t"].iloc[0] == pd.Timestamp("2023-10-09", tz="UTC")


def test_prepare_limit_series(fake_ts24):
    get_adapter("cesnet_ts24").prepare(limit_series=2)
    _, meta = load_processed("cesnet_ts24")
    assert meta["n_series"] == 2


def test_validate_levels(fake_ts24):
    get_adapter("cesnet_ts24").prepare()
    df, meta = load_processed("cesnet_ts24")
    rep, summary = V.run("cesnet_ts24", df, meta)
    lv = dict(zip(rep["series_id"], rep["level"]))
    assert lv["inst_0000"] == "OK" and lv["inst_0001"] == "OK"
    assert lv["inst_0002"] == "WARN"                                  # thiếu 10 %
    r3 = rep.set_index("series_id").loc["inst_0003"]
    assert r3["level"] == "WARN" and r3["isolated_zeros"] == 1 and r3["longest_flat_h"] >= 2
    assert summary["passed"] and (processed_dir("cesnet_ts24") / "validate_report.csv").exists()


def test_validate_errors():
    t = pd.date_range("2024-01-01", periods=6, freq="600s", tz="UTC")
    bad = pd.DataFrame({"series_id": "a", "t": t.delete(3).append(t[[1]]), "load": [1, 2, -3, 4, 5, 6.0]})
    row = V.check_series("a", bad.sort_values("t"), 600)
    assert row["level"] == "ERROR"
    assert row["duplicates"] == 1 and row["negatives"] == 1 and row["irregular_steps"] >= 1


def test_explore_ts24(fake_ts24):
    get_adapter("cesnet_ts24").prepare()
    assert main(["validate", "cesnet_ts24"]) == 0
    assert main(["explore", "cesnet_ts24", "--vnf", "fw_t2micro"]) == 0
    out = results_root() / "explore" / "cesnet_ts24__fw_t2micro"
    eligible = (out / "eligible_series.txt").read_text().split()
    assert eligible == ["inst_0000", "inst_0003"]
    summ = pd.read_csv(out / "summary.csv").set_index("series_id")
    p99 = np.percentile(fake_ts24["pps"][0], 99)
    assert summ.loc["inst_0000", "c_peak"] == int(np.ceil(p99 / (13000 * 0.8)))
    assert summ.loc["inst_0000", "daily_acf"] > 0.8
    assert (out / "report.html").read_text(encoding="utf-8").count("data:image/png") >= 2
    assert json.loads((out / "explore.json").read_text())["n_eligible"] == 2


def test_agg23_pipeline(fake_agg23, capsys):
    assert main(["prepare", "cesnet_agg23"]) == 0
    assert "packet_rate / load = 1.000" in capsys.readouterr().out
    df, meta = load_processed("cesnet_agg23")
    assert meta["step_s"] == 60 and meta["n_series"] == 1
    np.testing.assert_allclose(df["load"].to_numpy(), fake_agg23["pps"], rtol=1e-9)
    assert main(["validate", "cesnet_agg23"]) == 0


def test_vigo_pipeline(fake_vigo):
    assert main(["prepare", "vigo_kpi"]) == 0
    df, meta = load_processed("vigo_kpi")
    assert meta["n_series"] == 3 and meta["step_s"] == 300
    assert meta["options"]["load_feature"] == "value"
    assert set(df["series_id"]) == {"sessions_00", "sessions_01", "sessions_02"}
    assert main(["validate", "vigo_kpi"]) == 0


def test_unknown_dataset():
    with pytest.raises(KeyError):
        get_adapter("khong_co")


def test_regularize_snaps_cesnet_like_times():
    """Mốc lệch pha (:03:49 rồi :04:56), mất 6 cửa sổ, mốc cách 956 s: tất cả về lưới 600 s đều đặn."""
    from nfvscale.data.base import regularize
    t = (list(pd.date_range("2023-10-28 23:03:49", periods=6, freq="600s", tz="UTC"))
         + list(pd.date_range("2023-10-29 01:03:49", periods=3, freq="600s", tz="UTC"))   # mất 6 cửa sổ
         + [pd.Timestamp("2023-10-29 01:34:56", tz="UTC"), pd.Timestamp("2023-10-29 01:50:52", tz="UTC")])
    df = pd.DataFrame({"series_id": "a", "t": t, "load": np.arange(len(t), dtype=float)})
    out, info = regularize(df, 600)
    dt = out["t"].diff().dropna().dt.total_seconds()
    assert (dt == 600).all()
    assert out["t"].iloc[0] == pd.Timestamp("2023-10-28 23:00", tz="UTC")
    assert info["slots_added"] == 6 + 1 and out["load"].isna().sum() == 7
    assert info["max_shift_s"] == 296 and info["duplicates_dropped"] == 0
    row = V.check_series("a", out, 600)
    assert row["irregular_steps"] == 0 and row["level"] != "ERROR"
