# Methodology

This document records how the project turns a churn dataset into a retention decision, and
why each choice was made. The notebooks show the working; this is the reasoning in one
place. Numbers quoted here come from `results/summary.json`.

## 1. What the data can and cannot say

**The data.** Kaggle `blastchar/telco-customer-churn`: 7,043 customers, one row each, with
tenure in months, contract, services, billing and a churn flag. There are no dates.

**What "churned" means.** IBM's extended release of the same customers (11.1.3, on Kaggle
as `ylchang/telco-customer-churn-1113`) labels every row `Quarter = Q3`. Each row has a
status of Joined (454), Stayed (4,720) or Churned (1,869). Read literally, the flag means
*left during one quarter*, with customers who left earlier missing from the data. Survival
analysis would then need delayed entry: each customer entering the risk set at about
`tenure − 3` months.

**That reading was tested and rejected** (notebook 04, Step 7).
- **The implied churn rate is implausible.** Taken literally, it means 9.5% of customers
  leave every month and the median customer lasts 3 months.
- **The customer base contradicts it.** If customers arrive at a steady rate, the number of
  customers at each tenure is proportional to the survival curve. The base has about 65% as
  many sixth-year customers as first-year customers. The literal reading predicts about 1%;
  the full-history reading predicts about 72%.

The analysis therefore treats each churner's tenure as a complete lifetime and each active
customer as censored at their tenure.

**What remains uncertain: the level of churn.**
- A 26.5% churn share is high for a telco, and IBM's sample most likely over-represents
  churners.
- **Robust to this:** the ranking of customers, hazard ratios, model comparisons and which
  customers to target first.
- **Likely too high:** absolute churn probabilities, value at risk and campaign returns.

**Leakage.**
- `tenure` is the survival time axis. Anything derived from it never enters the Cox model:
  `TotalCharges`, `tenure_band` and `charge_drift`.
- In the IBM extended data:
  - `Satisfaction Score` separates the classes almost perfectly (churners 1–3, everyone else
    3–5), so it never enters a model.
  - `Churn Score` is IBM's own model output, so it doesn't either.

## 2. One horizon, one value

Every dollar figure uses the same terms:

| | Definition |
|---|---|
| Horizon | 24 months, discounted at 10% a year, applied monthly (present value of 24 monthly payments = 21.9) |
| Margin | 60% of the monthly charge |
| Value of a churner who is saved | monthly charge × margin × 21.9: the saved customer is assumed to stay for the horizon |
| Offer | $60 per customer contacted, whether or not they would have left |
| Save rate | 30%: the share of would-be churners kept *for the whole horizon* by the offer |

**All four inputs are assumed, not measured,** and each is stress-tested.

**How to read the save rate.** An offer that only buys a year is worth roughly half the save
rate.

**The ratio is what matters.** Who is targeted depends only on offer cost ÷ save rate:
- In the classifier cost model, dividing the total cost by the save rate leaves a function of
  the ratio alone.
- In expected-value targeting, the rule is VaR > offer ÷ save rate.

So the sensitivity analysis is a single curve over that ratio. The dollar figures scale with
the save rate.

## 3. Who churns: classifiers and the cost model (notebooks 02–03)

**The cost model.** It follows the framework of cost-sensitive-fraud-detection:
- Price every outcome, sweep the threshold, and choose the cheapest.
- **Change 1:** a missed churner costs *their own* value, not an average.
- **Change 2:** the threshold is chosen on out-of-fold training predictions and applied
  once to the test set. The fraud project found that thresholds tuned on the holdout drift.

**Models compared.**
- A month-to-month rule.
- L1 logistic regression: the most regularised model within 0.001 CV log loss of the best.
- Random Forest and XGBoost, class-weighted and tuned with Optuna.
  - Their probabilities are recalibrated with isotonic regression, because class weighting
    inflates them.
  - Their hyperparameters are pinned in `params/tuned_params.json`, because Optuna does not
    reproduce across machines.

**Choosing between them.** The comparison is in dollars on identical terms, and a paired
bootstrap decides whether a difference is real. The tuned trees tie logistic regression, so
logistic regression is kept: it is calibrated, readable and simple.

## 4. When: survival analysis (notebook 04)

- **Exploratory:** Kaplan-Meier curves and log-rank tests by driver.
- **Cox proportional hazards.**
  - Contract violates proportional hazards (Schoenfeld test), so the model is **stratified
    on contract**: each contract has its own baseline hazard.
  - Concordance uses the expected lifetime, because the partial hazard ignores the strata.
- **Remaining lifetime for each active customer.** It uses survival conditional on current
  tenure: S(c + t) / S(c).
- **The tail.** Fewer than a dozen customers per contract remain at risk near month 72. So
  each curve beyond month 60 continues at the constant hazard it showed over months 36–60.
- **Parametric check.** Weibull, log-logistic and log-normal AFT models were fitted as a
  check (Step 8). The best by AIC, log-normal:
  - ranks customers as well (test concordance 0.854 against 0.855);
  - fits contract types worse;
  - expects the same average value at risk across the active base, and ranks customers
    similarly (rank correlation 0.91).

  So the extension does not drive the results. Where it matters, it is the more
  conservative of the two.

## 5. Who is worth keeping: value at risk and targeting (notebook 05)

**Three values per active customer.** For a customer paying `m` a month, with conditional
survival S(t | c):

```
full value      F   = m × margin × Σ disc_t                  worth if kept
CLV                 = m × margin × Σ disc_t × S(t | c)       expected, allowing for churn
value at risk   VaR = m × margin × Σ disc_t × (1 − S(t | c)) expected loss to churn
                CLV + VaR = F
```

**What an offer recovers.** An offer recovers `save_rate × VaR` in expectation and costs
the offer whether or not the customer would have left.

**The decision rule: target when `save_rate × VaR > offer_cost`.** The action matrix is a
communication tool that sits alongside it:
- risk is the probability of leaving within 24 months, cut at 50%;
- value is full value, cut at the median.

**Why the matrix uses full value rather than CLV.** CLV already falls as risk rises, so it
would share a component with the risk axis.

**The defect this replaced** (found 9 Dec 2026).
- **What the first version did:** it set benefit = classifier score × save rate × CLV.
- **Why that was wrong:**
  - The classifier's score has no time window, so reading it as a 24-month probability was
    unjustified.
  - CLV already allowed for churn, so churn was counted twice.
  - The value side used a different horizon from the 12-month classifier cost model.
- **The effect:** what an offer can recover was overstated for every contract type. The
  campaign shrank from 1,235 customers and $68.2k to 834 customers and $30.8k, and the
  priority segment's return fell from 170% to 99%.

**The classifier's role now.** It is an independent cross-check. Its ranking correlates with
the survival risk at 0.80. Weighted by value, 72% of its top 834 customers are on the
expected-value list.

## 6. What the extended release adds, and what it cannot (notebook 06)

IBM's extended release (11.1.3) covers the same 7,043 customers. Every ID joins, and churn
and monthly charges agree on every row. It adds four things.

**Churn reasons.** About 56% of churners left over price or to a competitor, which an offer
could address. About a third left over service, mostly the attitude of support staff, which
needs a fix, not a discount. A few percent moved away or died. The grouping is a judgement,
coded once in `data.REASON_BUCKETS`.
- **The classifier cannot see reasons.** Churners it flags and churners it misses have the
  same reason mix.
- **The save-rate assumption looks optimistic.** If only offer-addressable churners can be
  saved, the assumed 30% means saving about half of them.

**IBM's CLTV.** It does not validate ours. It tracks tenure (Spearman 0.41) much more than
the monthly bill (0.15), and correlates with our CLV at 0.19. IBM does not publish its
formula. It reads as a backward-looking loyalty score, while ours is forward-looking margin.
The value side is validated by notebook 04's own checks instead: calibration against
Kaplan-Meier and the AFT comparison.

**Leakage.** `Satisfaction Score` and `Churn Score` are excluded from every model
(`data.LEAKAGE_COLUMNS`), and the data show why:
- No churner has a churn score below 65.
- Satisfaction scores of 1 and 2 belong only to churners, and 4 and 5 only to stayers.
- Each separates churners better (AUC 0.94 and 0.95) than an honest model can (0.84 out of
  fold).

**Past offers.** IBM's `Offer` column is a tenure band. Offer E went only to customers in
their first months and A only to the longest-standing, with no overlap. Churn by offer is
churn by tenure, so these data say nothing about the save rate.

## 7. Measuring the save rate (notebook 07)

The save rate is assumed, and every money figure depends on it. Only a randomised holdout
on the call list can measure it.
- **Readout:** churn within a fixed window, intention to treat.
- **Estimate:** save rate = 1 − churn(treated) / churn(holdout).
- **Effect the test must detect:** the break-even save rate. Above it, the campaign pays.

**Feasibility is the finding.** One wave of the 834-customer list cannot detect break-even
(18.6%) at any readout window or split, because churn over a few months is rare even on a
high-risk list. A 12-month window over three quarterly waves, with 80% of the list treated,
can. It gives up the least assumed benefit to the holdout of the designs that can, and
reaches a decision after about 18 months.

**Safeguards:**
- Assignment is a salted hash of the customer ID.
- A sample-ratio check runs at assignment and at readout.
- The decision rule (scale, stop, or run another wave) is fixed before launch. Its error
  rates are simulated in the notebook.

The power calculation uses the model's churn levels, which section 1 says are likely
inflated. The plan is re-powered on the first wave's measured control churn.

Once randomised data exist, an uplift model can target customers the offer actually changes.
Notebook 06 suggests that is far from everyone.

## 8. Reproducibility

- All logic lives in the `churn/` package, which is covered by offline pytest tests. Each
  key function was deliberately broken to prove a test catches it.
- Seeds are fixed throughout, including logistic regression's `saga` solver, which shuffles
  the data. Two full runs give an identical `results/summary.json` on the same machine.
- Across machines, the tree models still move by a few hundred dollars even with pinned
  parameters. Every other section reproduces exactly.
- `requirements-lock.txt` records the exact versions behind the committed outputs.
- README, FINDINGS and the dashboard are generated from `results/summary.json`. A check fails
  the build if a committed document drifts from the results, or if a verdict in the wording
  (a tie, "most", "cannot detect") is no longer supported by the numbers.
- The segment and call-list tables are rebuilt independently in DuckDB SQL (`sql/`,
  notebook 08). The SQL Kaplan-Meier matches lifelines to about 1e-15, and the SQL call list
  holds the same customers as notebook 05. Tests check both on synthetic data.

## 9. What this does not do

**Not testable with this data**
- **Time-based validation:** there are no dates, so the train/test split is stratified
  random.
- **Seasonality and price changes:** one snapshot can't show them.

**Not modelled**
- **Uplift:** the model finds customers likely to leave, not customers whose decision the
  offer would change. Some "saves" would have stayed anyway.
- **What an offer does to future margin:** a saved customer is assumed to keep their bill.
  Discounts lower future margin.

**Designed, not run**
- **Measuring the save rate:** the holdout experiment is designed (notebook 07) but not run.
  Until it is, the save rate is an assumption.
