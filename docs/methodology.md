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

## 6. Reproducibility

- All logic lives in the `churn/` package, which is covered by offline pytest tests. Each
  key function was deliberately broken to prove a test catches it.
- Seeds are fixed throughout, including logistic regression's `saga` solver, which shuffles
  the data. Two full runs give an identical `results/summary.json` on the same machine.
- Across machines, the tree models still move by a few hundred dollars even with pinned
  parameters. Every other section reproduces exactly.
- `requirements-lock.txt` records the exact versions behind the committed outputs.

## 7. What this does not do

**Not testable with this data**
- **Time-based validation:** there are no dates, so the train/test split is stratified
  random.
- **Seasonality and price changes:** one snapshot can't show them.

**Not modelled**
- **Uplift:** the model finds customers likely to leave, not customers whose decision the
  offer would change. Some "saves" would have stayed anyway.
- **What an offer does to future margin:** a saved customer is assumed to keep their bill.
  Discounts lower future margin.

**Planned**
- **Measuring the save rate:** a holdout experiment is designed in notebook 07 (planned,
  E14).
