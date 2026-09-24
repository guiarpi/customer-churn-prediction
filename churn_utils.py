"""Shared helpers for the customer-churn-prediction notebooks.

Keeps three things in one place so every notebook uses identical terms:
  1. Data loading (kagglehub first, IBM GitHub mirror as fallback)
  2. The business assumptions behind the cost model
  3. The cost functions used to pick and compare decision thresholds
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
PLOTS_DIR = ROOT / "plots"

RAW_FILE = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
KAGGLE_HANDLE = "blastchar/telco-customer-churn"
IBM_FALLBACK_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)

RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Business assumptions (ASSUMED, not measured: every one is sensitivity-tested)
# ---------------------------------------------------------------------------
GROSS_MARGIN = 0.60        # share of monthly revenue that is profit
OFFER_COST = 60.0          # $ per customer targeted: credit/discount plus contact cost
SAVE_RATE = 0.30           # share of true churners who stay because of the offer
RETAINED_MONTHS = 12       # months a saved churner is assumed to stay (notebooks 02-03)
CLV_HORIZON_MONTHS = 24    # horizon for survival-based CLV (notebooks 04-05)
ANNUAL_DISCOUNT_RATE = 0.10


def load_raw(verbose: bool = True) -> pd.DataFrame:
    """Return the raw Telco churn table (7,043 x 21).

    Tries kagglehub first (same pattern as the Fraud Detection project). If Kaggle
    is unreachable or not configured, falls back to IBM's published copy of the
    identical dataset. The file is cached in data/ and never committed.
    """
    DATA_DIR.mkdir(exist_ok=True)
    local = DATA_DIR / RAW_FILE
    if not local.exists():
        try:
            import kagglehub

            path = kagglehub.dataset_download(KAGGLE_HANDLE)
            shutil.copy(os.path.join(path, RAW_FILE), local)
            source = "Kaggle (kagglehub)"
        except Exception as exc:  # network, credentials, or policy failure
            if verbose:
                print(f"kagglehub unavailable ({type(exc).__name__}); using IBM mirror.")
            pd.read_csv(IBM_FALLBACK_URL).to_csv(local, index=False)
            source = "IBM GitHub mirror"
    else:
        source = "local cache"
    df = pd.read_csv(local)
    if verbose:
        print(f"Loaded {df.shape[0]:,} rows x {df.shape[1]} columns from {source}.")
    return df


# ---------------------------------------------------------------------------
# Cost model
# ---------------------------------------------------------------------------
def value_at_stake(monthly_charges, months=RETAINED_MONTHS, margin=GROSS_MARGIN):
    """Gross profit lost if a churner leaves = monthly charge x months x margin."""
    return np.asarray(monthly_charges, dtype=float) * months * margin


def campaign_cost(proba, y_true, value, threshold, offer_cost=OFFER_COST,
                  save_rate=SAVE_RATE):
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


def setup_plots():
    import matplotlib.pyplot as plt
    import seaborn as sns

    PLOTS_DIR.mkdir(exist_ok=True)
    sns.set_style("whitegrid")
    plt.rcParams["figure.figsize"] = (11, 6)
    plt.rcParams["font.size"] = 11
    plt.rcParams["axes.titleweight"] = "bold"
