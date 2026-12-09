"""Synthetic fixtures: no Kaggle download and no data/ folder needed to run the tests."""
import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def scored(rng):
    """1,000 customers with a churn label, a churn probability that carries signal, and a value."""
    n = 1000
    p = rng.uniform(0, 1, n)
    y = (rng.uniform(0, 1, n) < p).astype(int)
    value = rng.uniform(100, 1000, n)
    return p, y, value


@pytest.fixture
def raw_telco():
    """A tiny frame with the raw Telco schema, covering the awkward cases."""
    rows = [
        # customerID, gender, senior, partner, dependents, tenure, phone, multiple, internet,
        # 6 add-ons, contract, paperless, payment, monthly, total, churn
        ["A", "Female", 0, "Yes", "No", 0, "Yes", "No", "DSL",
         "Yes", "No", "No", "No", "No", "No", "Two year", "No", "Mailed check", 50.0, " ", "No"],
        ["B", "Male", 1, "No", "No", 10, "No", "No phone service", "Fiber optic",
         "No", "No", "No", "No", "Yes", "Yes", "Month-to-month", "Yes", "Electronic check", 80.0, "800", "Yes"],
        ["C", "Male", 0, "No", "Yes", 30, "Yes", "Yes", "No",
         "No internet service", "No internet service", "No internet service", "No internet service",
         "No internet service", "No internet service", "One year", "No", "Bank transfer (automatic)", 20.0, "650", "No"],
        ["D", "Female", 0, "Yes", "Yes", 72, "Yes", "Yes", "Fiber optic",
         "Yes", "Yes", "Yes", "Yes", "Yes", "Yes", "Two year", "Yes", "Credit card (automatic)", 110.0, "7900", "No"],
    ]
    cols = ["customerID", "gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService",
            "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
            "TechSupport", "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling",
            "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn"]
    return pd.DataFrame(rows, columns=cols)
