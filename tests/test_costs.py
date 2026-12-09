import numpy as np
import pytest

from churn import config, costs


def test_value_at_stake_is_a_discounted_annuity_of_the_margin():
    v = costs.value_at_stake([100.0, 50.0], months=12, margin=0.6, annual_rate=0.0)
    np.testing.assert_allclose(v, [720.0, 360.0])
    v24 = costs.value_at_stake([100.0], months=24, margin=0.6, annual_rate=0.10)[0]
    assert 0.6 * 100 * 21 < v24 < 0.6 * 100 * 24     # discounting takes about 9% off 24 months
    assert costs.annuity_months(24, 0.10) == pytest.approx(costs.discount_factors(24, 0.10).sum())


def test_discount_factors_compound_to_the_annual_rate():
    d = costs.discount_factors(12, annual_rate=0.10)
    assert d[-1] == pytest.approx(1 / 1.10)
    assert np.all(np.diff(d) < 0)


def test_doing_nothing_costs_the_value_of_all_churners(scored):
    p, y, v = scored
    r = costs.campaign_cost(p, y, v, threshold=1.01)  # nobody targeted
    assert r["n_targeted"] == 0
    assert r["total_cost"] == pytest.approx(costs.do_nothing_cost(y, v))


def test_targeting_everyone_spends_one_offer_per_customer(scored):
    p, y, v = scored
    r = costs.campaign_cost(p, y, v, threshold=0.0, offer_cost=60, save_rate=0.3)
    assert r["n_targeted"] == len(y)
    assert r["offer_spend"] == pytest.approx(60 * len(y))
    assert r["value_lost"] == pytest.approx(0.7 * v[y == 1].sum())
    assert r["churners_targeted"] + r["churners_missed"] == y.sum()
    assert r["wasted_offers"] == (y == 0).sum()


def test_perfect_foresight_beats_doing_nothing_and_everyone(scored):
    p, y, v = scored
    nothing = costs.do_nothing_cost(y, v)
    perfect = costs.campaign_cost(y, y, v, 0.5)["total_cost"]
    everyone = costs.campaign_cost(np.ones_like(p), y, v, 0.5)["total_cost"]
    assert perfect < nothing
    assert perfect < everyone


def test_optimal_threshold_minimises_the_cost_curve(scored):
    p, y, v = scored
    curve = costs.cost_curve(p, y, v)
    t = costs.optimal_threshold(p, y, v)
    assert curve.loc[curve.threshold == t, "total_cost"].iloc[0] == curve["total_cost"].min()


def test_saving_agrees_with_campaign_cost(scored):
    p, y, v = scored
    flag = p >= 0.4
    expected = costs.do_nothing_cost(y, v) - costs.campaign_cost(p, y, v, 0.4)["total_cost"]
    assert costs.saving(flag, y, v) == pytest.approx(expected)


def test_ev_rule_depends_only_on_offer_cost_over_save_rate(scored):
    p, _, v = scored
    a = costs.ev_flag(p, v, offer_cost=20, save_rate=0.1)
    b = costs.ev_flag(p, v, offer_cost=40, save_rate=0.2)
    c = costs.ev_flag(p, v, offer_cost=60, save_rate=0.3)
    assert a.any()
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(b, c)


def test_paired_bootstrap_is_reproducible_and_centred(scored):
    p, y, v = scored
    flags = {"model": p >= 0.5, "nobody": np.zeros_like(p, dtype=bool)}
    b1 = costs.bootstrap_savings(flags, y, v, n_boot=200, seed=1)
    b2 = costs.bootstrap_savings(flags, y, v, n_boot=200, seed=1)
    assert b1.equals(b2)
    assert (b1["nobody"] == 0).all()
    point = costs.saving(flags["model"], y, v)
    lo, hi = b1["model"].quantile([0.01, 0.99])
    assert lo < point < hi


def test_default_assumptions_are_the_documented_ones():
    assert (config.OFFER_COST, config.SAVE_RATE, config.GROSS_MARGIN) == (60.0, 0.30, 0.60)
    assert config.ANNUAL_DISCOUNT_RATE == 0.10
    assert config.HORIZON_MONTHS == 24
    assert not hasattr(config, "RETAINED_MONTHS")    # one horizon everywhere (E8)
