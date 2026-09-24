# Customer Churn: Findings

> Analysis of 7,043 subscription telco customers (1,869 churned, 26.5%).
> All figures come from the executed notebooks. Every business assumption is stated and stress-tested.

---

## Summary for a decision-maker

About one customer in four has left, and they take 30.5% of monthly revenue with them,
because churners pay more than average. Churn is concentrated: **month-to-month customers
make up 89% of all churners**, and most leave in their first year.

A retention campaign only makes money if it is aimed carefully. Sending an offer to
everyone loses money. Aiming it with the model and each customer's lifetime value turns
the same budget into profit:

| Who gets the $60 offer (5,174 active customers) | Customers | Expected net benefit | Return on offer spend |
|---|---|---|---|
| Everyone | 5,174 | **-$98.8k** | -32% |
| Every month-to-month customer (the usual rule) | 2,220 | $25.0k | 19% |
| High-risk, high-value customers only ("priority") | 397 | $40.4k | **170%** |
| **Customers where expected recovery beats the offer cost** | **1,235** | **$68.2k** | 92% |

**Recommendation:** run the priority campaign first (397 customers, $1.70 back for every
$1 spent), measure the real save rate with a holdout group, then widen it to the full
1,235-customer list once the numbers are confirmed.

---

## 1. What drives churn

| Driver | Churn rate | Effect on churn risk (survival model) |
|---|---|---|
| Month-to-month vs two-year contract | 42.7% vs 2.8% | The dominant factor; month-to-month customers have a median lifetime of 35 months, while 94% of two-year customers are still active at six years |
| Fibre internet | 41.9% (DSL 19.0%) | 2.9x the monthly churn risk of customers without internet |
| Electronic cheque payment | 45.3% (auto-pay 15-17%) | 1.9x the risk of credit-card auto-pay |
| Online security / tech support | 15% with vs 42% without (internet customers) | Each cuts risk by roughly 30-45% |
| First year of tenure | 47.4% | 5.4% of customers are gone after one month, 15.7% after a year |

Fibre is not just a price effect: at the same bill level, fibre customers still churn at
several times the rate of DSL customers. That points to a product or service experience
problem worth investigating separately. Gender has no effect at all.

---

## 2. How good is the model, in operational terms

The logistic regression model ranks customers well (ROC-AUC 0.84 on unseen customers).
What that means for a retention team, on a held-out group of 1,409 customers:

- At the chosen setting it flags **380 customers, of whom 60% really are about to leave**,
  and it finds **61% of all leavers**.
- The month-to-month rule finds more leavers (88%) but only 43% of the people it flags
  are real leavers, so it spends twice as much on offers for a quarter of the benefit.
- **The precision/recall trade-off is a budget decision.** Each extra leaver found costs
  more wasted offers. The cost model sets the cut-off where the next offer stops paying
  for itself, instead of at an arbitrary 50%.

On that held-out group the model saves **$15.9k against doing nothing**, 44% of what a
perfect crystal ball could save ($36.3k), and four times what the month-to-month rule
saves ($4.0k). That is about **$11k per 1,000 customers**.

**More complex models did not help.** Tuned Random Forest and XGBoost models scored
slightly higher on accuracy metrics but saved the same money (within about $250, well
inside the statistical noise). The simpler model was kept because its probabilities are
reliable out of the box and every driver can be explained to the team.

---

## 3. Three actions for the retention team

1. **Call the 397 priority customers first.** They are almost all month-to-month fibre
   customers paying about $90 a month, with a 59% chance of leaving and an average
   24-month value of $924. Together they hold **$367k of lifetime value, $214k of it at
   risk**. Expected return: $1.70 per $1 of offer spend.
2. **Move customers onto contracts, auto-pay and protection add-ons.** These are the
   three levers the models agree on. The 2,190 low-risk, high-value "upsell"
   customers are the natural audience: they hold 41% of all value at risk simply
   because there are so many of them, and a longer contract or a security bundle
   locks them in before they drift.
3. **Do not spend retention money on low-value customers just because they look risky.**
   285 high-risk customers have too little value left to justify a full offer; a
   no-cost nudge (switch to auto-pay, a service check-in) is the right tool there.

---

## 4. Key numbers

| | |
|---|---|
| Churn rate | 26.5% (1,869 of 7,043) |
| Share of monthly revenue lost to churners | 30.5% |
| Held-out saving at the cost-optimal setting | $15.9k per 1,409 customers (44% of the maximum possible) |
| Active base 24-month lifetime value | $3.67M (20% below a "nobody leaves" estimate) |
| Top segment at risk | Priority retention: 397 customers, $367k of value, $214k at risk |
| Best campaign (expected value rule) | 1,235 customers, $68.2k expected net benefit |
| Priority campaign break-even | Pays whenever more than 11% of approached leavers stay (with a $60 offer) |

---

## 5. What these numbers depend on

Four inputs are **assumed**, not measured: a $60 offer cost, a 30% save rate, a 60%
gross margin and a 10% annual discount rate. They were tested across wide ranges:

- **Save rate matters most.** Moving it from 30% to 50% roughly triples the saving;
  at 10%, a campaign is barely worth running. It is the first number to measure, with
  a randomised holdout of customers who are not contacted.
- **The model protects against bad economics.** When offers are expensive or rarely
  work, the recommended cut-off rises until it targets almost nobody, so the downside
  stays near zero instead of the -$98.8k of contacting everyone.
- **Model choice barely matters** by comparison: about 1% of the saving.

Other limits: the data is a single snapshot with no dates, so seasonality and price
changes are invisible; remaining lifetimes that run past five years of tenure are extrapolated; and a "saved"
customer is assumed to keep their previous value, while in practice some would have
stayed anyway and discounts reduce future margin.
