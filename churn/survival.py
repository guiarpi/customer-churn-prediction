"""Survival modelling: Cox design matrix, per-customer survival curves, the tail extension and
conditional (remaining) lifetime for customers who are still active.

Leakage guard: tenure is the time axis, so it and everything derived from it
(TotalCharges, tenure_band, charge_drift) never enter the covariates. MonthlyCharges is
also left out: it is almost a linear combination of the service flags.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from churn import config
from churn.costs import discount_factors
from churn.data import ADDONS


def cox_frame(d: pd.DataFrame, keep_contract_as: str = "dummies") -> pd.DataFrame:
    """Cox design matrix with `duration` and `event`. Lowest-risk levels are the reference
    (two-year contract, no internet, credit-card auto-pay). With keep_contract_as="strata"
    the raw Contract column is kept for stratification instead of dummies."""
    X = pd.DataFrame(index=d.index)
    X["duration"], X["event"] = d["duration"], d["event"]
    X["senior"] = d["SeniorCitizen"]
    for c in ["Partner", "Dependents", "PhoneService", "MultipleLines", "PaperlessBilling"] + ADDONS:
        X[c] = (d[c] == "Yes").astype(int)
    X["Fiber_optic"] = (d["InternetService"] == "Fiber optic").astype(int)
    X["DSL"] = (d["InternetService"] == "DSL").astype(int)
    X["Pay_electronic_check"] = (d["PaymentMethod"] == "Electronic check").astype(int)
    X["Pay_mailed_check"] = (d["PaymentMethod"] == "Mailed check").astype(int)
    X["Pay_bank_transfer"] = (d["PaymentMethod"] == "Bank transfer (automatic)").astype(int)
    if keep_contract_as == "dummies":
        X["Month_to_month"] = (d["Contract"] == "Month-to-month").astype(int)
        X["One_year"] = (d["Contract"] == "One year").astype(int)
    elif keep_contract_as == "strata":
        X["Contract"] = d["Contract"]
    else:
        raise ValueError("keep_contract_as must be 'dummies' or 'strata'")
    return X


def survival_matrix(cph, X: pd.DataFrame, times) -> np.ndarray:
    """Survival curves as an (n_customers, len(times)) array in the row order of X.

    lifelines groups rows by stratum internally, so its output columns are re-aligned to
    X.index here (see HANDOFF pitfalls)."""
    sf = cph.predict_survival_function(X, times=times)
    return sf[X.index].T.values


def extend_tail(S: np.ndarray, tail_start: int = config.TAIL_START,
                fit_from: int = config.TAIL_FIT_FROM,
                max_t: int = config.MAX_OBSERVED_TENURE + config.LIFETIME_HORIZON) -> np.ndarray:
    """Extend survival curves defined on months 0..tail_start (or more) out to max_t.

    Beyond `tail_start` each curve continues at the constant monthly hazard it showed between
    `fit_from` and `tail_start`. Returns an (n, max_t + 1) array indexed by month."""
    S = np.asarray(S, dtype=float)
    tail_h = -np.log(np.clip(S[:, tail_start], 1e-9, 1) / np.clip(S[:, fit_from], 1e-9, 1)) / (tail_start - fit_from)
    ext_t = np.arange(tail_start + 1, max_t + 1)
    return np.hstack([S[:, :tail_start + 1],
                      S[:, [tail_start]] * np.exp(-np.outer(tail_h, ext_t - tail_start))])


def conditional_survival(S_ext: np.ndarray, tenure, horizon: int = config.LIFETIME_HORIZON) -> np.ndarray:
    """S(c + h | alive at c) = S(c + h) / S(c) for h = 1..horizon. Shape (n, horizon)."""
    c = np.asarray(tenure, dtype=int)
    rows = np.arange(len(c))
    S_c = np.clip(S_ext[rows, c], 1e-9, 1)
    return np.column_stack([S_ext[rows, c + h] / S_c for h in range(1, horizon + 1)])


def monthly_discount_factors(months: int, annual_rate: float = config.ANNUAL_DISCOUNT_RATE) -> np.ndarray:
    """Discount factor for months 1..months (see costs.discount_factors)."""
    return discount_factors(months, annual_rate)


def remaining_lifetime(cond: np.ndarray, tenure, clv_horizon: int = config.CLV_HORIZON_MONTHS,
                       annual_rate: float = config.ANNUAL_DISCOUNT_RATE,
                       tail_start: int = config.TAIL_START) -> pd.DataFrame:
    """Per-customer outputs from a conditional survival matrix (n, horizon):

    p_churn_3m, _6m, _12m     probability of leaving within the next 3, 6 and 12 months
    p_churn_24m               probability of leaving within the next `clv_horizon` months
    median_remaining          months until conditional survival falls to 0.5 (NaN if beyond horizon)
    expected_months_24        expected months retained in the next `clv_horizon` (area under the curve)
    discounted_months_24      the same, discounted: CLV = monthly x margin x this
    discounted_months_lost_24 discounted months expected to be lost to churn in the horizon:
                              value at risk = monthly x margin x this. The two discounted
                              columns add up to the discounted annuity of the horizon.
    uses_extrapolation        the CLV window passes the start of the extrapolated tail
    """
    horizon = np.arange(1, cond.shape[1] + 1)
    below = cond <= 0.5
    disc = monthly_discount_factors(clv_horizon, annual_rate)
    window = cond[:, :clv_horizon]
    return pd.DataFrame({
        "p_churn_3m": 1 - cond[:, 2],
        "p_churn_6m": 1 - cond[:, 5],
        "p_churn_12m": 1 - cond[:, 11],
        "p_churn_24m": 1 - cond[:, clv_horizon - 1],
        "median_remaining": np.where(below.any(axis=1), horizon[below.argmax(axis=1)], np.nan),
        "expected_months_24": window.sum(axis=1),
        "discounted_months_24": (window * disc).sum(axis=1),
        "discounted_months_lost_24": ((1 - window) * disc).sum(axis=1),
        "uses_extrapolation": (np.asarray(tenure) + clv_horizon) > tail_start,
    })
