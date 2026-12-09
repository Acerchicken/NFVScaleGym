import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from fake_tszoo import write_fake_database  # noqa: E402

T0 = 1696809600  # 2023-10-09 00:00 UTC


@pytest.fixture
def env_dirs(tmp_path, monkeypatch):
    monkeypatch.setenv("NFV_DATA", str(tmp_path / "Data"))
    monkeypatch.setenv("NFV_RESULTS", str(tmp_path / "results"))
    return tmp_path


def _daily(n, step_s, mean, amp, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(n) * step_s
    return mean * (1 + amp * np.sin(2 * np.pi * t / 86400)) * rng.uniform(0.95, 1.05, n)


@pytest.fixture
def fake_ts24(env_dirs):
    """4 institution giả, 14 ngày, bước 10 phút."""
    n = 14 * 144
    pps = {
        0: _daily(n, 600, 100_000, 0.5, 0),   # cao điểm ~150k pps -> ~15 máy: đạt
        1: _daily(n, 600, 1_000, 0.5, 1),     # quá nhỏ: 1 máy, không đạt
        2: _daily(n, 600, 30_000, 0.5, 2),    # thiếu 10 % dữ liệu: không đạt
        3: _daily(n, 600, 200_000, 0.3, 3),   # ~25 máy, có số 0 lạc loài và đoạn đứng yên: đạt nhưng WARN
    }
    pps[3][100] = 0.0
    pps[3][500:512] = pps[3][500]
    series = {i: {"n_packets": v * 600, "n_flows": v / 10, "n_bytes": v * 600 * 800} for i, v in pps.items()}
    missing = {2: list(range(200, 200 + n // 10))}
    path = write_fake_database(
        str(env_dirs / "Data/tszoo/databases/CESNET-TimeSeries24/CESNET-TimeSeries24-institutions-minutes.h5"),
        "institutions", "10_minutes", "id_institution", T0, 600, n, series, missing)
    return {"path": path, "pps": pps, "n": n, "missing": missing}


@pytest.fixture
def fake_agg23(env_dirs):
    n = 3 * 1440
    pps = _daily(n, 60, 5_000_000, 0.4, 7)
    series = {0: {"packets": pps * 60, "packet_rate": pps, "bytes": pps * 60 * 900, "no_flows": pps / 20}}
    path = write_fake_database(
        str(env_dirs / "Data/tszoo/databases/CESNET-AGG23/CESNET-AGG23-CESNET2-minute.h5"),
        "CESNET2", "1_minute", "id", T0, 60, n, series)
    return {"path": path, "pps": pps, "n": n}


@pytest.fixture
def fake_vigo(env_dirs):
    n = 7 * 288
    series = {i: {"value": np.clip(_daily(n, 300, 400 + 100 * i, 0.6, i), 0, 1000)} for i in range(3)}
    path = write_fake_database(
        str(env_dirs / "Data/tszoo/databases/Vigo-NetworkOperatorKPIs/"
                       "Vigo-NetworkOperatorKPIs-sessions-network_operator-5_minutes.h5"),
        "network_operator", "5_minutes", "ts_id", T0, 300, n, series)
    return {"path": path, "series": series, "n": n}
