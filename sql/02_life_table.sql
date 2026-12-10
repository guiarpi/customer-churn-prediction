-- life_table: Kaplan-Meier survival by contract, in SQL.
-- Duration = tenure in months, event = churned (the same convention as notebook 04).
-- S(t) = product over event times s <= t of (1 - d_s / n_s), where n_s counts customers
-- with tenure >= s (still at risk) and d_s those who churned at s. The product is taken
-- as EXP(SUM(LN(.))); a step with d_s = n_s sets S to 0 from that point on.
CREATE OR REPLACE TABLE life_table AS
WITH steps AS (
    SELECT contract, tenure AS t, COUNT(*) AS leaving, SUM(churned) AS churned
    FROM customers
    GROUP BY contract, tenure
),
at_risk AS (
    SELECT
        contract, t, leaving, churned,
        SUM(leaving) OVER (PARTITION BY contract ORDER BY t DESC
                           ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS n_at_risk
    FROM steps
)
SELECT
    contract,
    t                                  AS tenure,
    n_at_risk,
    churned,
    leaving - churned                  AS censored,
    churned / n_at_risk                AS hazard,
    CASE
        WHEN MAX(CASE WHEN churned = n_at_risk THEN 1 ELSE 0 END)
             OVER (PARTITION BY contract ORDER BY t) = 1 THEN 0.0
        ELSE EXP(SUM(LN(1 - churned / n_at_risk))
                 OVER (PARTITION BY contract ORDER BY t))
    END                                AS survival
FROM at_risk
ORDER BY contract, t;
