import numpy as np
import pandas as pd
import pytest

from churn import survival, targeting


def test_clv_with_no_churn_and_no_discount_equals_naive():
    m = np.array([20.0, 100.0])
    np.testing.assert_allclose(targeting.clv(m, [24, 24]), targeting.naive_clv(m))


def test_discounted_clv_is_below_naive():
    m = np.array([50.0])
    disc_months = survival.monthly_discount_factors(24).sum()
    assert targeting.clv(m, [disc_months])[0] < targeting.naive_clv(m)[0]


def test_segments_cover_the_four_boxes():
    seg = targeting.assign_segments(p_churn=[0.9, 0.9, 0.1, 0.1], clv_values=[900, 100, 900, 100],
                                    risk_threshold=0.5, clv_cut=500)
    assert list(seg["segment"]) == targeting.SEGMENT_ORDER


def test_cut_points_are_inclusive():
    seg = targeting.assign_segments([0.44], [500.0], risk_threshold=0.44, clv_cut=500.0)
    assert seg["segment"].iloc[0] == "Priority retention"


@pytest.fixture
def base():
    return pd.DataFrame({"p_churn": [0.5, 0.2, 0.8], "clv": [1000.0, 400.0, 600.0]})


def test_campaign_arithmetic(base):
    r = targeting.campaign(base, offer_cost=60, save_rate=0.3)
    recovered = 0.3 * (0.5 * 1000 + 0.2 * 400 + 0.8 * 600)
    assert r["customers"] == 3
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
    ev = targeting.expected_net_benefit(base["p_churn"], base["clv"], 60, 0.3)
    chosen = targeting.campaign(base[ev > 0], 60, 0.3)["net_benefit"]
    for mask in [[True, True, True], [True, False, False], [False, False, True], [True, True, False]]:
        assert chosen >= targeting.campaign(base[mask], 60, 0.3)["net_benefit"] - 1e-9
