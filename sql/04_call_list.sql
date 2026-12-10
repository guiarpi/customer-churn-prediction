-- call_list: customers whose expected net benefit from an offer is positive,
-- save_rate x value at risk - offer cost > 0, best first, with the running share of benefit.
-- Variables: offer_cost, save_rate (assumed; set by churn.sql.build).
CREATE OR REPLACE TABLE call_list AS
WITH scored AS (
    SELECT
        customer_id, segment, contract, internet_service, payment_method, monthly_charges,
        p_churn_24m, median_remaining, value_at_risk,
        getvariable('save_rate') * value_at_risk - getvariable('offer_cost') AS expected_net_benefit
    FROM segments
)
SELECT
    ROW_NUMBER() OVER (ORDER BY expected_net_benefit DESC, customer_id) AS priority,
    *,
    SUM(expected_net_benefit) OVER (ORDER BY expected_net_benefit DESC, customer_id
                                    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
        / SUM(expected_net_benefit) OVER ()                               AS cumulative_share
FROM scored
WHERE expected_net_benefit > 0
ORDER BY priority;
