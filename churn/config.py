"""Paths, seeds and every business assumption, in one place.

Every notebook, test and build script reads these values from here, so the whole project
works on identical terms. The four business inputs are ASSUMED, not measured, and each one
is sensitivity-tested in the notebooks.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
PLOTS_DIR = ROOT / "plots"
RESULTS_DIR = ROOT / "results"
PARAMS_DIR = ROOT / "params"
SUMMARY_FILE = RESULTS_DIR / "summary.json"
TUNED_PARAMS_FILE = PARAMS_DIR / "tuned_params.json"

RAW_FILE = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
KAGGLE_HANDLE = "blastchar/telco-customer-churn"
IBM_FALLBACK_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# ---------------------------------------------------------------------------
# Business assumptions (ASSUMED, not measured: every one is sensitivity-tested)
# ---------------------------------------------------------------------------
GROSS_MARGIN = 0.60        # share of monthly revenue that is profit
OFFER_COST = 60.0          # $ per customer targeted: credit/discount plus contact cost
SAVE_RATE = 0.30           # share of true churners who stay because of the offer
RETAINED_MONTHS = 12       # months a saved churner is assumed to stay (notebooks 02-03)
CLV_HORIZON_MONTHS = 24    # horizon for survival-based CLV (notebooks 04-05)
ANNUAL_DISCOUNT_RATE = 0.10

# Survival tail: few customers pass 60 months, so the curve is extended beyond TAIL_START
# at the hazard observed between TAIL_FIT_FROM and TAIL_START.
TAIL_START = 60
TAIL_FIT_FROM = 36
MAX_OBSERVED_TENURE = 72
LIFETIME_HORIZON = 120     # months ahead scored for each active customer
COX_PENALIZER = 0.01
