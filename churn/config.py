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

# IBM's extended release of the same 7,043 customers (11.1.3): churn reasons, IBM's CLTV,
# satisfaction, past offers. Kaggle only; licence to be checked before publishing (E19).
EXTENDED_HANDLE = "ylchang/telco-customer-churn-1113"
EXTENDED_DIR = DATA_DIR / "ibm_extended"
EXTENDED_FILES = ["Telco_customer_churn_status.xlsx", "Telco_customer_churn_services.xlsx",
                  "Telco_customer_churn_demographics.xlsx"]

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# ---------------------------------------------------------------------------
# Business assumptions (ASSUMED, not measured: every one is sensitivity-tested)
# ---------------------------------------------------------------------------
GROSS_MARGIN = 0.60        # share of monthly revenue that is profit
OFFER_COST = 60.0          # $ per customer targeted: credit/discount plus contact cost
SAVE_RATE = 0.30           # share of would-be churners kept for the horizon by the offer
HORIZON_MONTHS = 24        # one value horizon everywhere: classifier cost model, CLV, targeting
ANNUAL_DISCOUNT_RATE = 0.10

# A saved churner is assumed to keep paying for the whole horizon. So the value of saving
# a churner is a discounted 24-month annuity of their margin (costs.value_at_stake), and the
# expected value an active customer puts at risk is that annuity weighted by their survival
# model probability of having left by each month (targeting.value_at_risk).
CLV_HORIZON_MONTHS = HORIZON_MONTHS  # alias kept for readability in the CLV code

# The 11.1.3 release labels every customer with Quarter = Q3: the churn flag reads as
# "left during one quarter". Notebook 04 tests that reading (delayed entry) and rejects it.
OBSERVATION_WINDOW_MONTHS = 3

# Survival tail: few customers pass 60 months, so the curve is extended beyond TAIL_START
# at the hazard observed between TAIL_FIT_FROM and TAIL_START.
TAIL_START = 60
TAIL_FIT_FROM = 36
MAX_OBSERVED_TENURE = 72
LIFETIME_HORIZON = 120     # months ahead scored for each active customer
COX_PENALIZER = 0.01
