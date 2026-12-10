"""Data for the retention dashboard (docs/index.html), built by build_dashboard.py.

Everything shown comes from results/summary.json or is recomputed from data/processed/ with
the same functions the notebooks use. The per-customer export carries no customer IDs:
only rounded risk and value, contract and segment, which the ROI calculator needs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from churn import config, results, sql, targeting

CONTRACTS = ["Month-to-month", "One year", "Two year"]


def active_base(customers: pd.DataFrame, survival_active: pd.DataFrame) -> pd.DataFrame:
    base = survival_active.merge(customers[["customerID", "MonthlyCharges", "Contract", "InternetService"]],
                                 on="customerID", validate="one_to_one")
    base["full_value"] = targeting.full_value(base["MonthlyCharges"])
    base["value_at_risk"] = targeting.value_at_risk(base["MonthlyCharges"], base["discounted_months_lost_24"])
    return base


def build_payload(summary: dict | None = None) -> dict:
    s = results.load() if summary is None else summary
    customers = pd.read_parquet(config.PROCESSED_DIR / "customers.parquet")
    surv = pd.read_parquet(config.PROCESSED_DIR / "survival_active.parquet")
    clv = s["clv"]

    con = sql.connect()
    sql.build(con, customers, surv, clv["risk_cut_p24"], clv["value_cut_full_value"])
    seg = sql.table(con, "segments")
    life = sql.table(con, "life_table")
    calls = sql.table(con, "call_list")
    con.close()

    # Per-customer rows for the calculator and the scatter: no IDs, rounded.
    seg = seg.sort_values(["p_churn_24m", "full_value"]).reset_index(drop=True)
    rows = {
        "risk": seg["p_churn_24m"].round(4).tolist(),
        "value": seg["full_value"].round(2).tolist(),
        "var": seg["value_at_risk"].round(2).tolist(),
        "contract": seg["contract"].map(CONTRACTS.index).tolist(),
        "segment": seg["segment"].map(targeting.SEGMENT_ORDER.index).tolist(),
    }
    # The calculator applies save_rate x VaR > offer to these rows: check that it reproduces notebook 05.
    var = np.array(rows["var"])
    ev = config.SAVE_RATE * var - config.OFFER_COST
    assert int((ev > 0).sum()) == clv["call_list"]["customers"], "dashboard rows do not reproduce the call list"
    assert abs(ev[ev > 0].sum() - clv["call_list"]["net_benefit"]) < 5, "dashboard rows do not reproduce the net benefit"

    km = {}
    for c in CONTRACTS:
        g = life[life["contract"] == c].sort_values("tenure")
        km[c] = {"t": g["tenure"].astype(int).tolist(), "s": g["survival"].round(4).tolist(),
                 "n": int(g["n_at_risk"].iloc[0])}

    preview = calls.head(15)[["priority", "segment", "contract", "internet_service", "monthly_charges",
                              "p_churn_24m", "value_at_risk", "expected_net_benefit"]]

    m, b = s["models"]["by_model"], s["models"]["bootstrap"]
    model_rows = []
    for key, label in [("rule_month_to_month", "Rule: month-to-month"), ("logistic", "Logistic regression"),
                       ("random_forest", "Random Forest"), ("xgboost", "XGBoost")]:
        model_rows.append({"label": label, "saving": m[key]["saving"], "lo": b[key]["lo"], "hi": b[key]["hi"],
                           "roc_auc": m[key]["roc_auc"], "precision": m[key]["precision"],
                           "recall": m[key]["recall"], "n_targeted": m[key]["n_targeted"]})

    return {
        "assumptions": {"offer_cost": config.OFFER_COST, "save_rate": config.SAVE_RATE,
                        "margin": config.GROSS_MARGIN, "discount": config.ANNUAL_DISCOUNT_RATE,
                        "horizon": config.HORIZON_MONTHS},
        "cuts": {"risk": clv["risk_cut_p24"], "value": clv["value_cut_full_value"]},
        "rows": rows,
        "contracts": CONTRACTS,
        "segments": targeting.SEGMENT_ORDER,
        "km": km,
        "models": model_rows,
        "ceiling": s["models"]["ceiling_saving"],
        "reasons": s["ibm_extended"]["bucket_share"],
        "preview": preview.to_dict("records"),
    }
