import numpy as np
import pandas as pd
import pytest

from churn import costs, survival, targeting


def test_clv_with_no_churn_and_no_discount_equals_naive():
    m = np.array([20.0, 100.0])
    np.testing.assert_allclose(targeting.clv(m, [24, 24]), targeting.naive_clv(m))


def test_discounted_clv_is_below_naive():
    m = np.array([50.0])
    disc_months = costs.annuity_months(24)
    assert targeting.clv(m, [disc_months])[0] < targeting.naive_clv(m)[0]


def test_clv_plus_value_at_risk_equals_full_value():
    """The identity the whole targeting logic rests on: CLV + VaR = F."""
    S_ext = survival.extend_tail(np.exp(-np.outer([0.0, 0.02, 0.15], np.arange(73))))
    cond = survival.conditional_survival(S_ext, tenure=[5, 30, 70])
    life = survival.remaining_lifetime(cond, tenure=[5, 30, 70])
    m = np.array([30.0, 70.0, 110.0])
    total = targeting.clv(m, life["discounted_months_24"]) + targeting.value_at_risk(m, life["discounted_months_lost_24"])
    np.testing.assert_allclose(total, targeting.full_value(m))
    np.testing.assert_allclose(targeting.full_value(m), costs.value_at_stake(m))


def test_value_at_risk_is_zero_without_churn_and_full_with_certain_immediate_churn():
    m = np.array([100.0])
    assert targeting.value_at_risk(m, [0.0])[0] == 0
    np.testing.assert_allclose(targeting.value_at_risk(m, [costs.annuity_months()]), targeting.full_value(m))


def test_segments_cover_the_four_boxes():
    seg = targeting.assign_segments(risk=[0.9, 0.9, 0.1, 0.1], value=[900, 100, 900, 100],
                                    risk_cut=0.5, value_cut=500)
    assert list(seg["segment"]) == targeting.SEGMENT_ORDER


def test_cut_points_are_inclusive():
    seg = targeting.assign_segments([0.5], [500.0], risk_cut=0.5, value_cut=500.0)
    assert seg["segment"].iloc[0] == "Priority retention"


@pytest.fixture
def base():
    return pd.DataFrame({"value_at_risk": [500.0, 80.0, 480.0], "p_churn_24m": [0.5, 0.2, 0.8]})


def test_campaign_arithmetic(base):
    r = targeting.campaign(base, offer_cost=60, save_rate=0.3)
    recovered = 0.3 * (500 + 80 + 480)
    assert r["customers"] == 3
    assert r["expected_saves"] == pytest.approx(0.3 * 1.5)
    assert r["value_recovered"] == pytest.approx(recovered)
    assert r["net_benefit"] == pytest.approx(recovered - 180)
    assert r["roi"] == pytest.approx((recovered - 180) / 180)


def test_empty_campaign_has_no_roi(base):
    r = targeting.campaign(base.iloc[:0])
    assert r["customers"] == 0 and np.isnan(r["roi"])


def test_break_even_save_rate_zeroes_the_net_benefit(base):
    be = targeting.break_even_save_rate(base, offer_cost=60)
    assert targeting.campaign(base, offer_cost=60, save_rate=be)["net_benefit"] == pytest.approx(0, abs=1e-9)


def test_expected_net_benefit_positive_set_maximises_campaign(base):
    ev = targeting.expected_net_benefit(base["value_at_risk"], 60, 0.3)
    chosen = targeting.campaign(base[ev > 0], 60, 0.3)["net_benefit"]
    for mask in [[True, True, True], [True, False, False], [False, False, True], [True, True, False]]:
        assert chosen >= targeting.campaign(base[mask], 60, 0.3)["net_benefit"] - 1e-9


def test_ratio_curve_matches_direct_campaigns(rng):
    var = rng.uniform(0, 1500, 500)
    df = pd.DataFrame({"value_at_risk": var})
    curve = targeting.ratio_curve(var, [200, 300]).set_index("ratio")
    for oc, sr in [(60, 0.3), (20, 0.1), (90, 0.3)]:
        r = oc / sr
        direct = targeting.campaign(df[targeting.expected_net_benefit(var, oc, sr) > 0], oc, sr)
        assert direct["net_benefit"] == pytest.approx(sr * curve.loc[r, "net_per_unit_save_rate"])
        assert direct["customers"] == curve.loc[r, "customers"]
