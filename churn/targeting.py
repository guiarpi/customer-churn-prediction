"""Customer lifetime value, value at risk, the risk x value action matrix, campaign ROI and
break-even.

Everything uses one horizon (config.HORIZON_MONTHS, discounted) and one source of risk,
the survival model. For an active customer with monthly margin m x margin:

    full value      F   = m x margin x sum_t disc_t                (worth if they never left)
    CLV                 = m x margin x sum_t disc_t x S(t | c)     (expected, with churn)
    value at risk   VaR = m x margin x sum_t disc_t x (1 - S(t|c)) (expected loss to churn)

so CLV + VaR = F. A retention offer that keeps a would-be churner for the horizon recovers
save_rate x VaR in expectation, and costs offer_cost whether or not they would have left.
(The earlier version multiplied a classifier score by CLV, which counted churn twice and
mixed a score with no time window with a 24-month value.)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from churn import config
from churn.costs import annuity_months

SEGMENT_NAMES = {
    ("High risk", "High value"): "Priority retention",
    ("High risk", "Low value"): "Low-cost / no intervention",
    ("Low risk", "High value"): "Upsell candidates",
    ("Low risk", "Low value"): "Monitor only",
}
SEGMENT_ORDER = ["Priority retention", "Low-cost / no intervention", "Upsell candidates", "Monitor only"]


def full_value(monthly_charges, margin=config.GROSS_MARGIN, months=config.HORIZON_MONTHS,
               annual_rate=config.ANNUAL_DISCOUNT_RATE):
    """Discounted margin over the horizon if the customer never left."""
    return np.asarray(monthly_charges, dtype=float) * margin * annuity_months(months, annual_rate)


def clv(monthly_charges, discounted_months, margin=config.GROSS_MARGIN):
    """CLV = monthly charge x expected discounted months retained x gross margin."""
    return np.asarray(monthly_charges, dtype=float) * np.asarray(discounted_months, dtype=float) * margin


def value_at_risk(monthly_charges, discounted_months_lost, margin=config.GROSS_MARGIN):
    """Expected discounted margin lost to churn over the horizon."""
    return np.asarray(monthly_charges, dtype=float) * np.asarray(discounted_months_lost, dtype=float) * margin


def naive_clv(monthly_charges, months=config.HORIZON_MONTHS, margin=config.GROSS_MARGIN):
    """CLV if nobody churned and money were not discounted."""
    return np.asarray(monthly_charges, dtype=float) * months * margin


def assign_segments(risk, value, risk_cut, value_cut) -> pd.DataFrame:
    """Risk level, value level and segment name per customer (high = at or above the cut)."""
    risk_level = np.where(np.asarray(risk) >= risk_cut, "High risk", "Low risk")
    value_level = np.where(np.asarray(value) >= value_cut, "High value", "Low value")
    return pd.DataFrame({"risk_level": risk_level, "value_level": value_level,
                         "segment": [SEGMENT_NAMES[(r, v)] for r, v in zip(risk_level, value_level)]})


def expected_net_benefit(var, offer_cost=config.OFFER_COST, save_rate=config.SAVE_RATE):
    """Per-customer expected net benefit of an offer: save_rate x value at risk - offer_cost.

    Depends on offer_cost and save_rate only through their ratio (up to scale)."""
    return save_rate * np.asarray(var, dtype=float) - offer_cost


def campaign(df: pd.DataFrame, offer_cost=config.OFFER_COST, save_rate=config.SAVE_RATE,
             var_col="value_at_risk", p_col="p_churn_24m") -> dict:
    """Expected result of offering every customer in df:
    recovered = save_rate x sum(VaR); net = recovered - n x offer_cost; ROI = net / spend."""
    n = len(df)
    recovered = float(save_rate * df[var_col].sum())
    spend = float(n * offer_cost)
    net = recovered - spend
    return {"customers": n,
            "expected_saves": float(save_rate * df[p_col].sum()) if p_col in df else np.nan,
            "value_recovered": recovered, "offer_spend": spend, "net_benefit": net,
            "roi": net / spend if spend else np.nan}


def break_even_save_rate(df: pd.DataFrame, offer_cost=config.OFFER_COST, var_col="value_at_risk") -> float:
    """Save rate at which offering everyone in df exactly pays for itself."""
    return float(offer_cost * len(df) / df[var_col].sum())


def ratio_curve(var, ratios) -> pd.DataFrame:
    """Expected-value targeting as a function of r = offer_cost / save_rate.

    The rule targets VaR > r, so who is targeted depends on r alone, and
    net benefit = save_rate x sum over targeted of (VaR - r). The curve reports the
    net benefit per unit of save rate; multiply by a save rate to get dollars."""
    var = np.asarray(var, dtype=float)
    rows = []
    for r in ratios:
        t = var > r
        rows.append({"ratio": float(r), "customers": int(t.sum()),
                     "net_per_unit_save_rate": float((var[t] - r).sum())})
    return pd.DataFrame(rows)
