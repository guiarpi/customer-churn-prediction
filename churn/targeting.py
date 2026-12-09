"""Customer lifetime value, the risk x value action matrix, campaign ROI and break-even."""
from __future__ import annotations

import numpy as np
import pandas as pd

from churn import config

SEGMENT_NAMES = {
    ("High risk", "High CLV"): "Priority retention",
    ("High risk", "Low CLV"): "Low-cost / no intervention",
    ("Low risk", "High CLV"): "Upsell candidates",
    ("Low risk", "Low CLV"): "Monitor only",
}
SEGMENT_ORDER = ["Priority retention", "Low-cost / no intervention", "Upsell candidates", "Monitor only"]


def clv(monthly_charges, discounted_months, margin=config.GROSS_MARGIN):
    """CLV = monthly charge x expected discounted months retained x gross margin."""
    return np.asarray(monthly_charges, dtype=float) * np.asarray(discounted_months, dtype=float) * margin


def naive_clv(monthly_charges, months=config.CLV_HORIZON_MONTHS, margin=config.GROSS_MARGIN):
    """CLV if nobody churned and money were not discounted."""
    return np.asarray(monthly_charges, dtype=float) * months * margin


def assign_segments(p_churn, clv_values, risk_threshold, clv_cut) -> pd.DataFrame:
    """Risk level, value level and segment name per customer (high = at or above the cut)."""
    risk = np.where(np.asarray(p_churn) >= risk_threshold, "High risk", "Low risk")
    value = np.where(np.asarray(clv_values) >= clv_cut, "High CLV", "Low CLV")
    return pd.DataFrame({"risk_level": risk, "value_level": value,
                         "segment": [SEGMENT_NAMES[(r, v)] for r, v in zip(risk, value)]})


def campaign(df: pd.DataFrame, offer_cost=config.OFFER_COST, save_rate=config.SAVE_RATE,
             p_col="p_churn", value_col="clv") -> dict:
    """Expected result of offering every customer in df:
    benefit = sum(p x save_rate x value) - n x offer_cost; ROI = benefit / spend."""
    n = len(df)
    recovered = float((df[p_col] * save_rate * df[value_col]).sum())
    spend = n * offer_cost
    net = recovered - spend
    return {"customers": n, "expected_saves": float((df[p_col] * save_rate).sum()),
            "value_recovered": recovered, "offer_spend": float(spend), "net_benefit": net,
            "roi": net / spend if spend else np.nan}


def expected_net_benefit(p_churn, value, offer_cost=config.OFFER_COST, save_rate=config.SAVE_RATE):
    """Per-customer expected net benefit of an offer: p x save_rate x value - offer_cost."""
    return np.asarray(p_churn) * save_rate * np.asarray(value, dtype=float) - offer_cost


def break_even_save_rate(df: pd.DataFrame, offer_cost=config.OFFER_COST,
                         p_col="p_churn", value_col="clv") -> float:
    """Save rate at which offering everyone in df exactly pays for itself."""
    return float(offer_cost * len(df) / (df[p_col] * df[value_col]).sum())
