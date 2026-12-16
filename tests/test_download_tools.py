"""Tải lại khi mạng đứt, in đường dẫn tải tay, ghép file tải tay."""
import hashlib
from pathlib import Path

import pytest

from nfvscale.cli import main
from nfvscale.data import get_adapter, tszoo


def test_urls_lists_zenodo_parts(env_dirs, capsys):
    assert main(["urls", "cesnet_ts24"]) == 0
    out = capsys.readouterr().out
    assert "CESNET-TimeSeries24-institutions-minutes.h5.001" in out
    assert "a080f559103c52b9f23551fdaf1c739b033d4e0dc9b8a4bafadb05b129f85955" in out


def test_target_names_match_library_paths(fake_ts24, fake_agg23, fake_vigo):
    for key, fx in (("cesnet_ts24", fake_ts24), ("cesnet_agg23", fake_agg23), ("vigo_kpi", fake_vigo)):
        db_cls, name = get_adapter(key).tszoo_target()
        assert tszoo.expected_path(db_cls, name).resolve() == Path(fx["path"]).resolve()


def test_import_file_joins_parts_and_checks_hash(fake_ts24, tmp_path, monkeypatch):
    src = Path(fake_ts24["path"])
    data = src.read_bytes()
    src.unlink()
    p1, p2 = tmp_path / "x.h5.001", tmp_path / "x.h5.002"
    p1.write_bytes(data[: len(data) // 2])
    p2.write_bytes(data[len(data) // 2:])
    db_cls, name = get_adapter("cesnet_ts24").tszoo_target()
    monkeypatch.setitem(db_cls.checksums, name, hashlib.sha256(data).hexdigest())
    with pytest.raises(ValueError):           # sai thứ tự -> SHA-256 không khớp
        tszoo.import_files(db_cls, name, [p2, p1])
    assert main(["import-file", "cesnet_ts24", str(p1), str(p2)]) == 0
    assert src.read_bytes() == data
    assert main(["prepare", "cesnet_ts24", "--limit-series", "2"]) == 0


def test_download_retries_until_success(env_dirs, monkeypatch, capsys):
    from nfvscale.data.adapters.cesnet_ts24 import CesnetTS24
    calls = {"n": 0}
    out_file = env_dirs / "done.h5"
    out_file.write_bytes(b"x")

    def flaky(self, download_source="auto"):
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("Could not download\n  https://zenodo.org/...: IncompleteRead")
        return out_file

    monkeypatch.setattr(CesnetTS24, "download", flaky)
    monkeypatch.setattr("time.sleep", lambda s: None)
    assert main(["download", "cesnet_ts24", "--retries", "5"]) == 0
    assert calls["n"] == 3
    calls["n"] = -10
    assert main(["download", "cesnet_ts24", "--retries", "2"]) == 1
    assert "Hết số lần thử" in capsys.readouterr().out
