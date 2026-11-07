"""Bước 2: VNF profile đọc được, mỗi số có nguồn và loại; lệnh profiles và provenance chạy."""
import math

import pytest
import yaml

from nfvscale.cli import main
from nfvscale.profiles import KINDS, available_profiles, load_profile

EXPECTED = {"fw_t2micro": 13000, "fw_cnf_quarter": 3250, "ids_snort_t2micro": 13000,
            "nat_t2micro": 9000, "nat_t2xlarge": 26000, "upf_oai_1core": 665}


def test_all_profiles_present():
    assert set(EXPECTED) <= set(available_profiles())
    assert "startup_templates" not in available_profiles()


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_profile_has_sources_and_kinds(name):
    p = load_profile(name)
    assert p.capacity == EXPECTED[name]
    for key in ["capacity", "price_usd_per_hour", "drain_s"]:
        assert p.param(key).kind in KINDS, key
    assert p.param("capacity").source, "năng lực phải ghi nguồn"
    assert p.startup.kind in KINDS and p.startup.source
    assert p.startup.median_s > 0 and p.startup.p90_s >= p.startup.median_s
    assert 0.5 < p.rho_sla < 1


def test_cnf_sla_keeps_rho_sla_like_t2micro():
    a, b = load_profile("fw_t2micro"), load_profile("fw_cnf_quarter")
    assert b.sla_p95_ms == 6.0
    assert abs(a.rho_sla - b.rho_sla) < 0.01
    # nếu giữ D = 1,5 ms thì instance 1/4 vCPU chỉ được bận 38 %
    assert 1 - math.log(20) / (3250 * 0.00145) < 0.4


def test_startup_template_and_override():
    cnf, upf = load_profile("fw_cnf_quarter"), load_profile("upf_oai_1core")
    assert (cnf.startup.median_s, cnf.startup.p90_s, cnf.startup.template) == (30, 60, "container")
    assert (upf.startup.median_s, upf.startup.p90_s) == (15, 30)
    assert load_profile("fw_t2micro").startup.median_s == 120
    # p90 = median x exp(1,2816 x sigma)
    assert abs(cnf.startup.median_s * math.exp(1.2816 * cnf.startup.sigma) - 60) < 0.01


def test_upf_utilization_sla():
    p = load_profile("upf_oai_1core")
    assert p.sla_kind == "utilization" and p.rho_sla == 0.9 and p.load_unit == "sessions"
    assert abs(p.capacity * 0.752 - 500) < 1   # 500 phiên = 752 millicore (5GC-Bench)


def test_old_schema_still_loads(tmp_path):
    old = {"name": "old", "load_unit": "pps", "capacity": {"value": 1000}, "price_usd_per_hour": {"value": 0.01},
           "startup_s": {"value": 60}, "sla": {"latency_p95_ms": 5}}
    f = tmp_path / "old.yaml"
    f.write_text(yaml.safe_dump(old), encoding="utf-8")
    p = load_profile(str(f))
    assert p.startup_s == 60 and p.startup.sigma == 0 and p.sla_kind == "latency" and p.sla_p95_ms == 5


def test_profiles_cli(capsys):
    assert main(["profiles"]) == 0
    out = capsys.readouterr().out
    for name in EXPECTED:
        assert name in out
    assert "ρ_SLA" in out


def test_provenance_cli_without_data(env_dirs, capsys):
    assert main(["provenance", "--scenario", "A_fw_cesnet"]) == 0
    out = capsys.readouterr().out
    for row in ["Tải λ(t)", "Năng lực μ", "Intra-step fluctuation", "Ngưỡng SLA D", "Trễ cơ bản", "Khởi động d",
                "Giá một instance", "c_min, c_max", "ρ_SLA"]:
        assert row in out, row
    md = (env_dirs / "results/provenance/A_fw_cesnet.md").read_text(encoding="utf-8")
    assert md.count("\n| ") >= 12 and "giả định" in md
