-- customers: one row per customer, from the cleaned table of notebook 01.
-- Input: a registered relation `customers_src` (data/processed/customers.parquet).
CREATE OR REPLACE TABLE customers AS
SELECT
    customerID          AS customer_id,
    tenure,
    churn::INTEGER      AS churned,
    Contract            AS contract,
    InternetService     AS internet_service,
    PaymentMethod       AS payment_method,
    MonthlyCharges      AS monthly_charges,
    TotalCharges        AS total_charges,
    n_services,
    auto_pay::INTEGER   AS auto_pay,
    split
FROM customers_src;

-- churn_by_segment: churn rate by contract and internet service, with subtotals.
CREATE OR REPLACE TABLE churn_by_segment AS
SELECT
    COALESCE(contract, 'All contracts')           AS contract,
    COALESCE(internet_service, 'All services')    AS internet_service,
    COUNT(*)                                      AS customers,
    SUM(churned)::INTEGER                         AS churners,
    AVG(churned)                                  AS churn_rate,
    AVG(monthly_charges)                          AS avg_monthly_charges
FROM customers
GROUP BY ROLLUP (contract, internet_service)
ORDER BY contract NULLS LAST, internet_service NULLS LAST;
