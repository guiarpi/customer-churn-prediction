import json

import numpy as np
import pandas as pd
import pytest

from churn import data, models, results


def test_clean_fills_blank_total_charges_with_zero(raw_telco):
    df = data.clean(raw_telco)
    assert df.loc[df.customerID == "A", "TotalCharges"].iloc[0] == 0.0
    assert df["churn"].tolist() == [0, 1, 0, 0]
    assert "No internet service" not in df[data.ADDONS].values
    assert "No phone service" not in df["MultipleLines"].values


def test_clean_rejects_a_blank_for_a_billed_customer(raw_telco):
    raw = raw_telco.copy()
    raw.loc[1, "TotalCharges"] = " "
    with pytest.raises(ValueError):
        data.clean(raw)


def test_derived_features(raw_telco):
    df = data.add_features(data.clean(raw_telco)).set_index("customerID")
    assert df.loc["A", "tenure_band"] == 0 and df.loc["D", "tenure_band"] == 3
    assert df.loc["C", "n_services"] == 2          # phone + multiple lines, no internet
    assert df.loc["D", "n_services"] == 9          # everything
    assert df.loc["B", "has_protection"] == 0 and df.loc["D", "has_protection"] == 1
    assert df.loc["C", "auto_pay"] == 1 and df.loc["B", "auto_pay"] == 0
    assert df.loc["A", "charge_drift"] == 0.0                  # tenure 0
    assert df.loc["B", "charge_drift"] == pytest.approx(0.0)   # 800 / 10 - 80


def test_encoding_drops_the_lowest_risk_reference_levels(raw_telco):
    X = data.encode(data.add_features(data.clean(raw_telco)))
    assert X.shape[1] == 27
    for ref in ["InternetService_No", "Contract_Two_year", "PaymentMethod_Credit_card_automatic"]:
        assert ref not in X.columns
    assert not any(" " in c or "(" in c for c in X.columns)
    assert X.select_dtypes("number").shape[1] == X.shape[1]


def test_split_is_stratified_and_deterministic():
    df = pd.DataFrame({"churn": np.r_[np.ones(250), np.zeros(750)].astype(int)})
    s1, s2 = data.split_labels(df), data.split_labels(df)
    assert s1.equals(s2)
    assert (s1 == "test").sum() == 200
    assert df.loc[s1 == "test", "churn"].mean() == pytest.approx(0.25)


def test_results_record_keeps_other_sections_and_cleans_types(tmp_path):
    path = tmp_path / "summary.json"
    results.record("a", {"x": np.float64(1 / 3), "n": np.int64(5), "flag": np.bool_(True)}, path)
    results.record("b", {"nested": {"y": float("nan")}, "list": [np.float32(0.5)]}, path)
    s = json.loads(path.read_text())
    assert s["a"] == {"x": 0.333333, "n": 5, "flag": True}
    assert s["b"] == {"nested": {"y": None}, "list": [0.5]}
    assert results.get("a.n", s) == 5
    results.record("a", {"x": 2}, path)
    assert results.load(path)["a"] == {"x": 2} and "b" in results.load(path)


def test_pinned_tuned_params_load(tmp_path):
    p = models.load_tuned_params()
    assert {"Random Forest", "XGBoost"} <= set(p)
    assert p["XGBoost"]["max_depth"] == 3
    out = tmp_path / "params.json"
    models.save_tuned_params({"Random Forest": {"max_depth": 4}}, out, note="test")
    assert models.load_tuned_params(out)["Random Forest"] == {"max_depth": 4}


def test_logistic_regression_is_seeded():
    """saga shuffles the data: without a seed every run differs slightly (found 9 Dec 2026)."""
    from churn import config

    assert models.make_lr()[-1].random_state == config.RANDOM_STATE
