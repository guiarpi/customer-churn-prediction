"""Loading, cleaning, derived features, encoding and the train/test split."""
from __future__ import annotations

import os
import shutil

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from churn import config

ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
          "StreamingTV", "StreamingMovies"]
BINARY_COLS = ["Partner", "Dependents", "PhoneService", "MultipleLines", "PaperlessBilling"] + ADDONS
ONEHOT_COLS = ["InternetService", "Contract", "PaymentMethod"]
# Dropped one-hot level per column: the lowest-risk category, so logistic-regression
# coefficients read as "risk relative to the safest option".
REFERENCE_LEVELS = ["InternetService_No", "Contract_Two year", "PaymentMethod_Credit card (automatic)"]
DERIVED = ["tenure_band", "n_services", "has_protection", "auto_pay", "charge_drift"]


def load_raw(verbose: bool = True) -> pd.DataFrame:
    """Return the raw Telco churn table (7,043 x 21).

    Tries kagglehub first. If Kaggle is unreachable or not configured, falls back to IBM's
    published copy of the identical dataset. The file is cached in data/ and never committed.
    """
    config.DATA_DIR.mkdir(exist_ok=True)
    local = config.DATA_DIR / config.RAW_FILE
    if not local.exists():
        try:
            import kagglehub

            path = kagglehub.dataset_download(config.KAGGLE_HANDLE)
            shutil.copy(os.path.join(path, config.RAW_FILE), local)
            source = "Kaggle (kagglehub)"
        except Exception as exc:  # network, credentials, or policy failure
            if verbose:
                print(f"kagglehub unavailable ({type(exc).__name__}); using IBM mirror.")
            pd.read_csv(config.IBM_FALLBACK_URL).to_csv(local, index=False)
            source = "IBM GitHub mirror"
    else:
        source = "local cache"
    df = pd.read_csv(local)
    if verbose:
        print(f"Loaded {df.shape[0]:,} rows x {df.shape[1]} columns from {source}.")
    return df


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Fix TotalCharges, add the 0/1 churn label, collapse redundant 'No ... service' levels.

    The blank TotalCharges all belong to tenure-0 customers who have not been billed yet,
    so they are zero, not missing.
    """
    df = raw.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    blank = df["TotalCharges"].isna()
    if not (df.loc[blank, "tenure"] == 0).all():
        raise ValueError("Blank TotalCharges found for a customer with tenure > 0.")
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
    df["churn"] = (df["Churn"] == "Yes").astype(int)
    for c in ADDONS:
        df[c] = df[c].replace("No internet service", "No")
    df["MultipleLines"] = df["MultipleLines"].replace("No phone service", "No")
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add the five derived features (see notebook 01 for the reasoning behind each)."""
    df = df.copy()
    df["tenure_band"] = pd.cut(df["tenure"], bins=[-1, 12, 24, 48, 72], labels=[0, 1, 2, 3]).astype(int)
    df["n_services"] = (
        (df["PhoneService"] == "Yes").astype(int)
        + (df["MultipleLines"] == "Yes").astype(int)
        + (df["InternetService"] != "No").astype(int)
        + sum((df[c] == "Yes").astype(int) for c in ADDONS)
    )
    df["has_protection"] = ((df["OnlineSecurity"] == "Yes") | (df["TechSupport"] == "Yes")).astype(int)
    df["auto_pay"] = df["PaymentMethod"].str.contains("automatic").astype(int)
    df["charge_drift"] = np.where(df["tenure"] > 0,
                                  df["TotalCharges"] / df["tenure"].clip(lower=1) - df["MonthlyCharges"],
                                  0.0)
    return df


def encode(df: pd.DataFrame) -> pd.DataFrame:
    """Deterministic encoding (nothing learned from data), so it is safe before the split."""
    X = pd.DataFrame(index=df.index)
    X["female"] = (df["gender"] == "Female").astype(int)
    X["senior"] = df["SeniorCitizen"].astype(int)
    for c in BINARY_COLS:
        X[c] = (df[c] == "Yes").astype(int)
    X["tenure"] = df["tenure"]
    X["MonthlyCharges"] = df["MonthlyCharges"]
    for c in DERIVED:
        X[c] = df[c]
    dummies = pd.get_dummies(df[ONEHOT_COLS], dtype=int)
    X = pd.concat([X, dummies.drop(columns=REFERENCE_LEVELS)], axis=1)
    X.columns = [c.replace(" ", "_").replace("(", "").replace(")", "") for c in X.columns]
    return X


def split_labels(df: pd.DataFrame) -> pd.Series:
    """'train' / 'test' per row: stratified random 80/20 (the data has no dates)."""
    _, idx_test = train_test_split(df.index, test_size=config.TEST_SIZE,
                                   random_state=config.RANDOM_STATE, stratify=df["churn"])
    split = pd.Series("train", index=df.index)
    split.loc[idx_test] = "test"
    return split


CUSTOMER_COLS = (["customerID", "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
                  "PhoneService", "MultipleLines", "InternetService"] + ADDONS
                 + ["Contract", "PaperlessBilling", "PaymentMethod", "MonthlyCharges", "TotalCharges"]
                 + DERIVED + ["churn", "split"])


def build_tables(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """From a cleaned, featured frame with a `split` column, return
    (customers: readable and unencoded, model_table: encoded features + split + churn)."""
    customers = df[CUSTOMER_COLS]
    model_table = pd.concat([df[["customerID", "split"]], encode(df), df["churn"]], axis=1)
    return customers, model_table


def save_tables(customers: pd.DataFrame, model_table: pd.DataFrame) -> None:
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    customers.to_parquet(config.PROCESSED_DIR / "customers.parquet", index=False)
    model_table.to_parquet(config.PROCESSED_DIR / "model_table.parquet", index=False)


def feature_names(model_table: pd.DataFrame) -> list[str]:
    return [c for c in model_table.columns if c not in ("customerID", "split", "churn")]


EXTENDED_COLUMNS = {
    "Customer ID": "customerID", "Quarter": "quarter", "Customer Status": "status",
    "Satisfaction Score": "satisfaction", "Churn Score": "ibm_churn_score", "CLTV": "ibm_cltv",
    "Churn Category": "churn_category", "Churn Reason": "churn_reason",
    "Offer": "offer", "Number of Referrals": "referrals", "Internet Type": "internet_type",
    "Avg Monthly GB Download": "avg_gb", "Tenure in Months": "tenure_ext", "Monthly Charge": "monthly_ext",
    "Contract": "contract_ext", "Churn Value": "churn_ext", "Age": "age",
}
# Never model features: they encode the label (see notebook 06 and docs/methodology.md).
LEAKAGE_COLUMNS = ["satisfaction", "ibm_churn_score", "status", "churn_category", "churn_reason"]


def load_extended(verbose: bool = True) -> pd.DataFrame:
    """IBM's extended release (11.1.3) of the same customers, one row per customer.

    Downloads the status, services and demographics files with kagglehub on first use and
    caches them in data/ibm_extended/ (never committed). Columns are renamed to
    EXTENDED_COLUMNS; contract labels are normalised to the Telco spelling."""
    config.EXTENDED_DIR.mkdir(parents=True, exist_ok=True)
    missing = [f for f in config.EXTENDED_FILES if not (config.EXTENDED_DIR / f).exists()]
    if missing:
        import kagglehub

        path = kagglehub.dataset_download(config.EXTENDED_HANDLE)
        for f in missing:
            shutil.copy(os.path.join(path, f), config.EXTENDED_DIR / f)
        source = "Kaggle (kagglehub)"
    else:
        source = "local cache"
    status, services, demo = (pd.read_excel(config.EXTENDED_DIR / f) for f in config.EXTENDED_FILES)
    ext = (status.merge(services, on="Customer ID", suffixes=("", "_svc"))
                 .merge(demo, on="Customer ID", suffixes=("", "_demo")))
    ext = ext[list(EXTENDED_COLUMNS)].rename(columns=EXTENDED_COLUMNS)
    ext["contract_ext"] = ext["contract_ext"].replace(
        {"Month-to-Month": "Month-to-month", "One Year": "One year", "Two Year": "Two year"})
    if verbose:
        print(f"Loaded IBM extended release: {ext.shape[0]:,} customers x {ext.shape[1]} columns from {source}.")
    return ext


# What a retention offer could do about each stated churn reason. A judgement, not data:
# an offer (discount, device, data) can answer a price or competitor reason; attitude and
# dissatisfaction need a service fix; moving away and death cannot be prevented.
REASON_BUCKETS = ["Offer can address", "Service fix", "Unknown", "Cannot be prevented"]
_CATEGORY_BUCKET = {"Competitor": "Offer can address", "Price": "Offer can address",
                    "Dissatisfaction": "Service fix", "Attitude": "Service fix", "Other": "Unknown"}


def reason_bucket(category: pd.Series, reason: pd.Series) -> pd.Series:
    """Map IBM's churn category and reason to REASON_BUCKETS (NaN for active customers)."""
    out = category.map(_CATEGORY_BUCKET)
    out[reason.isin(["Moved", "Deceased"])] = "Cannot be prevented"
    return out
