"""DuckDB SQL layer: the customer, life-table, segment and call-list tables in plain SQL.

The SQL files in sql/ run in order against a DuckDB connection. Inputs are registered
pandas frames (`customers_src`, optionally `survival_src`); business assumptions are
passed as DuckDB variables, read in SQL with getvariable(), so they still live only in
churn.config. Tests check each table against the Python implementation.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from churn import config, costs

SQL_DIR = config.ROOT / "sql"
CUSTOMER_FILES = ["01_customers.sql", "02_life_table.sql"]
VALUE_FILES = ["03_segments.sql", "04_call_list.sql"]


def connect(path: str | Path = ":memory:"):
    import duckdb

    return duckdb.connect(str(path))


def set_variables(con, **values) -> None:
    for name, value in values.items():
        con.execute(f"SET VARIABLE {name} = ?", [value])


def run_file(con, name: str) -> None:
    con.execute((SQL_DIR / name).read_text())


def build(con, customers: pd.DataFrame, survival_active: pd.DataFrame | None = None,
          risk_cut: float | None = None, value_cut: float | None = None,
          offer_cost: float = config.OFFER_COST, save_rate: float = config.SAVE_RATE,
          margin: float = config.GROSS_MARGIN) -> list[str]:
    """Build the tables. Value tables need survival_active and both segment cuts."""
    con.register("customers_src", customers)
    for f in CUSTOMER_FILES:
        run_file(con, f)
    if survival_active is not None:
        if risk_cut is None or value_cut is None:
            raise ValueError("risk_cut and value_cut are needed to build the segment tables")
        con.register("survival_src", survival_active)
        set_variables(con, margin=float(margin), annuity_months=float(costs.annuity_months()),
                      risk_cut=float(risk_cut), value_cut=float(value_cut),
                      offer_cost=float(offer_cost), save_rate=float(save_rate))
        for f in VALUE_FILES:
            run_file(con, f)
    return [r[0] for r in con.execute("SHOW TABLES").fetchall()]


def table(con, name: str) -> pd.DataFrame:
    return con.execute(f"SELECT * FROM {name}").df()
