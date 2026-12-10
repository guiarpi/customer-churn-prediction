import numpy as np
import pandas as pd
import pytest

from churn import survival


def exponential_curves(hazards, months=73):
    t = np.arange(months)
    return np.exp(-np.outer(hazards, t))


def test_tail_extension_is_identity_for_a_constant_hazard():
    S = exponential_curves([0.01, 0.03])
    ext = survival.extend_tail(S, tail_start=60, fit_from=36, max_t=192)
    assert ext.shape == (2, 193)
    expected = exponential_curves([0.01, 0.03], months=193)
    np.testing.assert_allclose(ext, expected, rtol=1e-12)


def test_tail_extension_is_continuous_and_non_increasing():
    t = np.arange(73)
    S = np.exp(-(0.002 * t) ** 1.3)[None, :]          # a non-exponential curve
    ext = survival.extend_tail(S)
    assert ext[0, 60] == S[0, 60]                       # joins exactly at the tail start
    assert np.all(np.diff(ext[0]) <= 1e-15)


def test_flat_curve_stays_flat():
    ext = survival.extend_tail(np.ones((1, 73)))
    np.testing.assert_allclose(ext, 1.0)


def test_conditional_survival_is_bounded_and_monotone():
    S_ext = survival.extend_tail(exponential_curves([0.02, 0.05, 0.0]))
    cond = survival.conditional_survival(S_ext, tenure=[0, 40, 72], horizon=120)
    assert cond.shape == (3, 120)
    assert np.all(cond <= 1 + 1e-12) and np.all(cond >= 0)
    assert np.all(np.diff(cond, axis=1) <= 1e-12)


def test_conditional_survival_of_exponential_is_memoryless():
    S_ext = survival.extend_tail(exponential_curves([0.02, 0.02]))
    cond = survival.conditional_survival(S_ext, tenure=[0, 50], horizon=24)
    np.testing.assert_allclose(cond[0], cond[1], rtol=1e-12)
    np.testing.assert_allclose(cond[0], np.exp(-0.02 * np.arange(1, 25)), rtol=1e-12)


def test_remaining_lifetime_outputs():
    S_ext = survival.extend_tail(exponential_curves([0.0, 0.1]))
    cond = survival.conditional_survival(S_ext, tenure=[10, 10])
    out = survival.remaining_lifetime(cond, tenure=[10, 50], clv_horizon=24, annual_rate=0.10)
    nobody_leaves, fast = out.iloc[0], out.iloc[1]
    assert nobody_leaves["p_churn_12m"] == pytest.approx(0.0)
    assert nobody_leaves["expected_months_24"] == pytest.approx(24.0)
    assert np.isnan(nobody_leaves["median_remaining"])
    assert nobody_leaves["discounted_months_24"] == pytest.approx(survival.monthly_discount_factors(24).sum())
    assert 0 < fast["expected_months_24"] < 24
    assert fast["median_remaining"] == 7                 # exp(-0.1 * 7) < 0.5 <= exp(-0.1 * 6)
    assert fast["p_churn_12m"] == pytest.approx(1 - np.exp(-1.2))
    assert fast["p_churn_3m"] == pytest.approx(1 - np.exp(-0.3))
    assert fast["p_churn_6m"] == pytest.approx(1 - np.exp(-0.6))
    assert list(out["uses_extrapolation"]) == [False, True]
    assert fast["p_churn_24m"] == pytest.approx(1 - np.exp(-2.4))
    assert nobody_leaves["discounted_months_lost_24"] == pytest.approx(0.0)
    annuity = survival.monthly_discount_factors(24).sum()
    np.testing.assert_allclose(out["discounted_months_24"] + out["discounted_months_lost_24"], annuity)


def test_discount_factors_compound_to_the_annual_rate():
    d = survival.monthly_discount_factors(12, annual_rate=0.10)
    assert d[-1] == pytest.approx(1 / 1.10)
    assert np.all(np.diff(d) < 0)


def test_cox_frame_excludes_tenure_derived_columns(raw_telco):
    from churn import data

    d = data.add_features(data.clean(raw_telco))
    d["duration"], d["event"] = d["tenure"], d["churn"]
    X = survival.cox_frame(d)
    for leaked in ["tenure", "TotalCharges", "tenure_band", "charge_drift", "MonthlyCharges"]:
        assert leaked not in X.columns
    assert {"Month_to_month", "One_year"} <= set(X.columns)
    Xs = survival.cox_frame(d, keep_contract_as="strata")
    assert "Contract" in Xs.columns and "Month_to_month" not in Xs.columns
    with pytest.raises(ValueError):
        survival.cox_frame(d, keep_contract_as="other")


def test_survival_matrix_realigns_stratified_output():
    """lifelines reorders rows by stratum; survival_matrix must return them in input order."""
    from lifelines import CoxPHFitter

    rng = np.random.default_rng(3)
    n = 300
    df = pd.DataFrame({
        "x": rng.normal(size=n),
        "g": rng.choice(["a", "b"], n),
    })
    df["duration"] = rng.integers(1, 60, n)
    df["event"] = rng.integers(0, 2, n)
    cph = CoxPHFitter(penalizer=0.01).fit(df, "duration", "event", strata=["g"])
    times = np.arange(0, 10)
    S = survival.survival_matrix(cph, df, times)
    for i in [0, 7, 150, 299]:
        single = cph.predict_survival_function(df.iloc[[i]], times=times).values[:, 0]
        np.testing.assert_allclose(S[i], single)
