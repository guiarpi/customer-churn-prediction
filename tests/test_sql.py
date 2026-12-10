"""The SQL layer must reproduce the Python implementation exactly."""
import numpy as np
import pandas as pd
import pytest
from lifelines import KaplanMeierFitter

from churn import costs, sql, targeting

pytest.importorskip("duckdb")


@pytest.fixture
def customers(rng):
    n = 600
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.5, 0.25, 0.25])
    tenure = rng.integers(0, 73, n)
    churn = (rng.uniform(0, 1, n) < np.where(contract == "Month-to-month", 0.4, 0.1)).astype(int)
    churn[tenure == 0] = 0
    df = pd.DataFrame({
        "customerID": [f"C{i:04d}" for i in range(n)], "tenure": tenure, "churn": churn,
        "Contract": contract, "InternetService": rng.choice(["DSL", "Fiber optic", "No"], n),
        "PaymentMethod": rng.choice(["Electronic check", "Mailed check"], n),
        "MonthlyCharges": rng.uniform(18, 120, n).round(2), "n_services": rng.integers(0, 9, n),
        "auto_pay": rng.integers(0, 2, n), "split": "train"})
    df["TotalCharges"] = df["MonthlyCharges"] * df["tenure"]
    # Every remaining two-year customer at the longest tenure churns: a step with d = n.
    top = df.loc[df["Contract"] == "Two year", "tenure"].max()
    df.loc[(df["Contract"] == "Two year") & (df["tenure"] == top), "churn"] = 1
    return df


@pytest.fixture
def survival(customers, rng):
    act = customers[customers["churn"] == 0]
    p24 = rng.uniform(0, 1, len(act))
    disc_months = costs.annuity_months()
    lost = p24 * disc_months * rng.uniform(0.3, 0.7, len(act))
    return pd.DataFrame({"customerID": act["customerID"].values, "tenure": act["tenure"].values,
                         "p_churn_12m": p24 / 2, "p_churn_24m": p24, "median_remaining": 30.0,
                         "discounted_months_24": disc_months - lost, "discounted_months_lost_24": lost})


@pytest.fixture
def con(customers, survival):
    c = sql.connect()
    sql.build(c, customers, survival, risk_cut=0.5, value_cut=700.0)
    return c


def test_life_table_matches_lifelines(con, customers):
    lt = sql.table(con, "life_table")
    for contract, g in customers.groupby("Contract"):
        km = KaplanMeierFitter().fit(g["tenure"], g["churn"]).survival_function_.iloc[:, 0]
        mine = lt[lt["contract"] == contract].set_index("tenure")["survival"]
        assert np.allclose(mine.values, km.loc[mine.index].values, atol=1e-9), contract
    two_year = lt[lt["contract"] == "Two year"]
    assert two_year["survival"].iloc[-1] == 0.0


def test_life_table_at_risk_counts(con, customers):
    lt = sql.table(con, "life_table")
    first = lt.sort_values("tenure").groupby("contract").first()
    assert first["n_at_risk"].to_dict() == customers["Contract"].value_counts().to_dict()


def test_churn_by_segment_rollup(con, customers):
    t = sql.table(con, "churn_by_segment")
    total = t[(t["contract"] == "All contracts") & (t["internet_service"] == "All services")].iloc[0]
    assert total["customers"] == len(customers)
    assert total["churn_rate"] == pytest.approx(customers["churn"].mean())


def test_segments_match_python(con, survival, customers):
    seg = sql.table(con, "segments").set_index("customer_id").loc[survival["customerID"]]
    m = customers.set_index("customerID").loc[survival["customerID"], "MonthlyCharges"].values
    assert np.allclose(seg["full_value"], targeting.full_value(m))
    assert np.allclose(seg["clv"], targeting.clv(m, survival["discounted_months_24"].values))
    assert np.allclose(seg["value_at_risk"], targeting.value_at_risk(m, survival["discounted_months_lost_24"].values))
    assert np.allclose(seg["clv"] + seg["value_at_risk"], seg["full_value"])
    py = targeting.assign_segments(survival["p_churn_24m"].values, seg["full_value"].values, 0.5, 700.0)
    assert (seg["segment"].values == py["segment"].values).all()


def test_call_list_matches_expected_value_rule(con):
    seg = sql.table(con, "segments")
    ev = targeting.expected_net_benefit(seg["value_at_risk"])
    cl = sql.table(con, "call_list")
    assert len(cl) == int((ev > 0).sum())
    assert cl["expected_net_benefit"].sum() == pytest.approx(ev[ev > 0].sum())
    assert cl["expected_net_benefit"].is_monotonic_decreasing
    assert cl["cumulative_share"].iloc[-1] == pytest.approx(1.0)


def test_value_tables_need_cuts(customers, survival):
    with pytest.raises(ValueError):
        sql.build(sql.connect(), customers, survival)
