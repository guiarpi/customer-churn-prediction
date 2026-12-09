"""The cost model used to choose and compare decision thresholds, in dollars.

Follows the framework of the cost-sensitive-fraud-detection project, with two changes: a
missed churner is priced at that customer's own value, and thresholds are chosen on
training folds rather than on the test set.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from churn import config


def discount_factors(months: int = config.HORIZON_MONTHS,
                     annual_rate: float = config.ANNUAL_DISCOUNT_RATE) -> np.ndarray:
    """Discount factor for months 1..months at an annual rate applied monthly."""
    r = (1 + annual_rate) ** (1 / 12) - 1
    return (1 + r) ** -np.arange(1, months + 1)


def annuity_months(months: int = config.HORIZON_MONTHS,
                   annual_rate: float = config.ANNUAL_DISCOUNT_RATE) -> float:
    """Present value of one dollar a month for `months` months (about 21.9 for 24 at 10%)."""
    return float(discount_factors(months, annual_rate).sum())


def value_at_stake(monthly_charges, months=config.HORIZON_MONTHS, margin=config.GROSS_MARGIN,
                   annual_rate=config.ANNUAL_DISCOUNT_RATE):
    """Gross profit a churner takes with them over the horizon, discounted:
    monthly charge x margin x annuity(months). This is also what saving them recovers."""
    return np.asarray(monthly_charges, dtype=float) * margin * annuity_months(months, annual_rate)


def campaign_cost(proba, y_true, value, threshold, offer_cost=config.OFFER_COST,
                  save_rate=config.SAVE_RATE):
    """Net cost of a retention campaign that targets everyone with proba >= threshold.

    total cost = value lost to churners who leave  +  offer spend
      * every churner who is not targeted is lost in full
      * a targeted churner is saved with probability `save_rate`
      * every targeted customer (churner or not) costs `offer_cost`

    Doing nothing therefore costs the full value of all churners; the saving of any
    strategy is measured against that.
    """
    proba = np.asarray(proba)
    y_true = np.asarray(y_true)
    value = np.asarray(value, dtype=float)
    targeted = proba >= threshold
    churn = y_true == 1

    lost_untargeted = value[churn & ~targeted].sum()
    lost_targeted = value[churn & targeted].sum() * (1 - save_rate)
    offer_spend = targeted.sum() * offer_cost
    return {
        "threshold": float(threshold),
        "n_targeted": int(targeted.sum()),
        "churners_targeted": int((churn & targeted).sum()),
        "churners_missed": int((churn & ~targeted).sum()),
        "wasted_offers": int((~churn & targeted).sum()),
        "value_lost": float(lost_untargeted + lost_targeted),
        "offer_spend": float(offer_spend),
        "total_cost": float(lost_untargeted + lost_targeted + offer_spend),
    }


def cost_curve(proba, y_true, value, thresholds=None, **kw) -> pd.DataFrame:
    if thresholds is None:
        thresholds = np.round(np.arange(0.01, 1.0, 0.01), 2)
    return pd.DataFrame([campaign_cost(proba, y_true, value, t, **kw) for t in thresholds])


def optimal_threshold(proba, y_true, value, **kw) -> float:
    curve = cost_curve(proba, y_true, value, **kw)
    return float(curve.loc[curve["total_cost"].idxmin(), "threshold"])


def do_nothing_cost(y_true, value) -> float:
    return float(np.asarray(value, dtype=float)[np.asarray(y_true) == 1].sum())


def saving(flag, y_true, value, offer_cost=config.OFFER_COST, save_rate=config.SAVE_RATE) -> float:
    """Saving vs doing nothing for a boolean targeting flag."""
    flag = np.asarray(flag, dtype=bool)
    y = np.asarray(y_true)
    v = np.asarray(value, dtype=float)
    lost = v[(y == 1) & ~flag].sum() + v[(y == 1) & flag].sum() * (1 - save_rate)
    return float(v[y == 1].sum() - (lost + flag.sum() * offer_cost))


def ev_flag(proba, value, offer_cost=config.OFFER_COST, save_rate=config.SAVE_RATE):
    """Per-customer expected-value rule: target if p x save_rate x value > offer_cost.

    Note it depends on offer_cost and save_rate only through their ratio.
    """
    return np.asarray(proba) * save_rate * np.asarray(value, dtype=float) > offer_cost


def bootstrap_savings(flags: dict, y_true, value, n_boot=2000, seed=config.RANDOM_STATE,
                      **kw) -> pd.DataFrame:
    """Paired bootstrap: resample customers, recompute each strategy's saving on the same draw."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y_true)
    v = np.asarray(value, dtype=float)
    flags = {k: np.asarray(f, dtype=bool) for k, f in flags.items()}
    out = {k: [] for k in flags}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        for k, f in flags.items():
            out[k].append(saving(f[idx], y[idx], v[idx], **kw))
    return pd.DataFrame(out)
