import numpy as np
import pytest

from churn import experiment


def test_sample_size_textbook_value():
    # 50% vs 60%, alpha 0.05 two-sided, 80% power: 388 per arm without continuity correction.
    assert experiment.sample_size(0.5, 0.6, two_sided=True) == (388, 388)


def test_sample_size_reaches_power_and_is_minimal():
    n_c, n_t = experiment.sample_size(0.30, 0.24, treat_ratio=2.0)
    assert n_t == int(np.ceil(2 * n_c))
    assert experiment.power(0.30, 0.24, n_c, n_t) >= 0.8
    assert experiment.power(0.30, 0.24, n_c - 5, int(2 * (n_c - 5))) < 0.8


def test_sample_size_rejects_no_effect():
    with pytest.raises(ValueError):
        experiment.sample_size(0.3, 0.3)


def test_min_detectable_save_rate_inverts_power():
    s = experiment.min_detectable_save_rate(0.3, 400, 400)
    assert experiment.power(0.3, 0.3 * (1 - s), 400, 400) == pytest.approx(0.8, abs=1e-6)
    assert experiment.min_detectable_save_rate(0.3, 4000, 4000) < s
    assert experiment.min_detectable_save_rate(0.1, 400, 400) > s          # rarer churn, harder
    assert np.isnan(experiment.min_detectable_save_rate(0.01, 20, 20))


def test_assignment_is_deterministic_and_order_free():
    ids = [f"C{i}" for i in range(5000)]
    a = experiment.assign(ids, salt="wave-1", treat_share=0.8)
    b = experiment.assign(ids[::-1], salt="wave-1", treat_share=0.8)[::-1]
    assert (a == b).all()
    assert (a == "treatment").mean() == pytest.approx(0.8, abs=0.02)
    c = experiment.assign(ids, salt="wave-2", treat_share=0.8)
    assert (a != c).mean() > 0.2


def test_srm_check():
    assert experiment.srm_pvalue(600, 400, 0.5) < 1e-9
    assert experiment.srm_pvalue(502, 498, 0.5) > 0.5
    assert experiment.srm_pvalue(800, 200, 0.8) == pytest.approx(1.0)


def test_analyse_recovers_save_rate():
    r = experiment.analyse(churned_treat=700, n_treat=10000, churned_control=1000, n_control=10000)
    assert r["save_rate"] == pytest.approx(0.30)
    assert r["ci_low"] < 0.30 < r["ci_high"]
    assert r["p_value"] < 1e-9
    null = experiment.analyse(100, 1000, 100, 1000)
    assert null["save_rate"] == pytest.approx(0.0)
    assert null["p_value"] == pytest.approx(0.5)
    assert null["ci_low"] < 0 < null["ci_high"]
