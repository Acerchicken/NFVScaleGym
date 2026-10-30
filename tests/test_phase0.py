"""Bước 0: gói cài được, dòng lệnh chạy, thư mục dữ liệu nằm trong .gitignore."""
from pathlib import Path

import nfvscale
from nfvscale import paths
from nfvscale.cli import main
from nfvscale.profiles import available_profiles, load_profile

REPO = Path(__file__).resolve().parent.parent


def test_version():
    assert nfvscale.__version__


def test_info_runs(env_dirs, capsys):
    assert main(["info"]) == 0
    out = capsys.readouterr().out
    assert "cesnet-tszoo" in out and "Dữ liệu" in out


def test_data_is_gitignored():
    lines = (REPO / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "/Data/" in lines and "/results/" in lines


def test_default_data_root_is_inside_repo(monkeypatch):
    monkeypatch.delenv("NFV_DATA", raising=False)
    assert paths.data_root() == paths.REPO_ROOT / "Data"


def test_data_root_env_override(env_dirs):
    assert paths.data_root() == (env_dirs / "Data").resolve()


def test_profile_fw_t2micro():
    assert "fw_t2micro" in available_profiles()
    p = load_profile("fw_t2micro")
    assert p.capacity == 13000 and p.load_unit == "pps"
    assert p.price_per_hour == 0.012 and p.rho_target == 0.8


def test_profile_fw_cnf_quarter():
    p = load_profile("fw_cnf_quarter")
    assert p.capacity == 3250 and p.raw["capacity"]["kind"] == "derived"
