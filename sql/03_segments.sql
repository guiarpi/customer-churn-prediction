-- segments: value and risk x value segment for each active customer.
-- Inputs: table `customers`; relation `survival_src` (data/processed/survival_active.parquet);
-- variables margin, annuity_months, risk_cut, value_cut (set by churn.sql.build).
-- full value = monthly x margin x annuity;  CLV = monthly x margin x discounted months kept;
-- value at risk = monthly x margin x discounted months lost, so CLV + VaR = full value.
CREATE OR REPLACE TABLE segments AS
WITH valued AS (
    SELECT
        c.customer_id, c.contract, c.internet_service, c.payment_method,
        c.monthly_charges, s.tenure, s.p_churn_12m, s.p_churn_24m, s.median_remaining,
        c.monthly_charges * getvariable('margin') * getvariable('annuity_months') AS full_value,
        c.monthly_charges * getvariable('margin') * s.discounted_months_24         AS clv,
        c.monthly_charges * getvariable('margin') * s.discounted_months_lost_24    AS value_at_risk
    FROM survival_src AS s
    JOIN customers AS c ON c.customer_id = s.customerID
    WHERE c.churned = 0
)
SELECT
    *,
    CASE WHEN p_churn_24m >= getvariable('risk_cut')  THEN 'High risk'  ELSE 'Low risk'  END AS risk_level,
    CASE WHEN full_value  >= getvariable('value_cut') THEN 'High value' ELSE 'Low value' END AS value_level,
    CASE
        WHEN p_churn_24m >= getvariable('risk_cut') AND full_value >= getvariable('value_cut') THEN 'Priority retention'
        WHEN p_churn_24m >= getvariable('risk_cut')                                         THEN 'Low-cost / no intervention'
        WHEN full_value  >= getvariable('value_cut')                                        THEN 'Upsell candidates'
        ELSE 'Monitor only'
    END AS segment
FROM valued;

-- segment_summary: the action matrix as a table.
CREATE OR REPLACE TABLE segment_summary AS
SELECT
    segment,
    COUNT(*)              AS customers,
    AVG(p_churn_24m)      AS avg_p_churn_24m,
    AVG(monthly_charges)  AS avg_monthly_charges,
    SUM(full_value)       AS full_value,
    SUM(clv)              AS clv,
    SUM(value_at_risk)    AS value_at_risk,
    SUM(value_at_risk) / SUM(SUM(value_at_risk)) OVER () AS share_of_value_at_risk
FROM segments
GROUP BY segment;
