# Customer Churn Prediction: Survival Analysis, Cost-Sensitive ML and CLV

Predicting which subscription customers will leave, **when** they will leave, and which of
them are **worth paying to keep**. Built on 7,043 telco customers, the project goes beyond a
churn classifier: a survival model estimates each customer's remaining lifetime, that
lifetime becomes a customer lifetime value, and risk and value together decide who gets a
retention offer, with every decision priced in dollars.

**[→ Read the findings](FINDINGS.md)**

---

## The Business Question

*Given a limited retention budget, which customers should receive an offer, and what will
the campaign return?*

A churn score alone cannot answer that. A customer with an 80% churn risk who pays $20 a
month is worth less effort than one with a 40% risk who pays $100 and would otherwise stay
for years. So the project answers three questions in sequence:

| Question | Method | Notebook |
|---|---|---|
| Who is likely to churn? | Logistic regression, Random Forest, XGBoost, cost-optimal thresholds | 02, 03 |
| When will they churn? | Kaplan-Meier, log-rank tests, stratified Cox proportional hazards | 04 |
| Who is worth keeping, and what does it return? | Survival-based CLV, risk x value matrix, campaign ROI | 05 |

---

## Headline Results

**Retention campaign on the 5,174 active customers** ($60 offer, 30% save rate, both assumed and stress-tested):

| Who gets the offer | Customers | Expected net benefit | ROI |
|---|---|---|---|
| Everyone | 5,174 | -$98.8k | -32% |
| Every month-to-month customer | 2,220 | $25.0k | 19% |
| Priority segment (high risk x high CLV) | 397 | $40.4k | **170%** |
| **Expected recovery > offer cost, per customer** | **1,235** | **$68.2k** | 92% |

**Model comparison on the held-out test set** (1,409 customers, threshold chosen on training folds):

| Approach | ROC-AUC | PR-AUC | Precision | Recall | Saving vs doing nothing | % of perfect targeting |
|---|---|---|---|---|---|---|
| Target everyone | n/a | n/a | 27% | 100% | -$25.8k | n/a |
| Rule: month-to-month contract | n/a | n/a | 43% | 88% | $4.0k | 11% |
| **Logistic regression (L1)** | 0.840 | 0.629 | 60% | 61% | **$15.9k** | **44%** |
| Random Forest (Optuna, calibrated) | 0.845 | 0.654 | 61% | 62% | $15.7k | 43% |
| XGBoost (Optuna, calibrated) | 0.845 | 0.661 | 59% | 67% | $15.6k | 43% |

Findings worth the click:

- **Better AUC, same money.** Tuned tree ensembles beat logistic regression on AUC and tie
  it in dollars. A paired bootstrap puts the difference at about $200 either way, with
  intervals spanning zero. The simpler, calibrated, explainable model was kept.
- **Risk and value are uncorrelated (r = +0.06).** A list sorted by churn score alone
  spends much of its budget on customers not worth saving. Per-customer expected-value
  targeting earns $28k more than the four-box matrix by reaching moderately risky,
  high-value customers the matrix leaves out.
- **Contract type breaks the Cox model's core assumption,** and the fix is part of the
  result: stratifying on contract gives each contract its own baseline hazard. Test
  concordance is 0.855.
- **The business assumptions matter far more than the model.** The save rate alone moves
  the result threefold; the choice between the three models moves it about 1%.

---

## Dataset

**[Kaggle: Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)** (IBM sample data)

- 7,043 customers x 21 columns: demographics, services, contract, billing, tenure, churn flag
- 1,869 churned (26.5%)
- Single snapshot, **no dates**: tenure is months with the company; `Churn = Yes` means the customer left

> The dataset is not included in this repo. `kagglehub` downloads it on first run; if
> Kaggle is unreachable, the loader falls back to IBM's published copy of the same file.

---

## Project Structure

```
customer-churn-prediction/
├── notebooks/
│   ├── 00-eda.ipynb                     # Churn by segment, distributions, correlations
│   ├── 01-feature-engineering.ipynb     # Cleaning, derived features, encoding, split
│   ├── 02-baseline-and-logistic.ipynb   # Month-to-month rule, logistic regression, cost model
│   ├── 03-advanced-models.ipynb         # RF + XGBoost, calibration, head-to-head in $
│   ├── 04-survival-analysis.ipynb       # Kaplan-Meier, log-rank, stratified Cox, remaining lifetime
│   ├── 05-customer-lifetime-value.ipynb # CLV, action matrix, campaign ROI, call list
│   ├── 06-churn-reasons-and-validation.ipynb # IBM extended release: churn reasons, CLTV, leakage
│   ├── 07-save-rate-experiment.ipynb    # Holdout test design: power, randomisation, decision rule
│   └── 08-sql-layer.ipynb               # DuckDB tables built from sql/, checked against Python
├── churn/                  # Package: config (assumptions), data, costs, survival, targeting,
│                           #   experiment, sql, models, results
├── sql/                    # DuckDB SQL: customers, Kaplan-Meier life table, segments, call list
├── tests/                  # pytest, offline (synthetic fixtures, no download needed)
├── params/                 # Pinned hyperparameters from the Optuna searches
├── results/summary.json    # Every headline number, written by the notebooks
├── plots/                  # Figures generated by the notebooks
├── docs/                   # Roadmap (future_enhancements.md), method (methodology.md)
├── FINDINGS.md             # Stakeholder summary, no code
├── HANDOFF.md              # Current state, decisions and next steps
├── requirements.txt / requirements-dev.txt / requirements-lock.txt
└── pyproject.toml
```

## Notebooks

| Notebook | What it does | Skills demonstrated |
|---|---|---|
| `00-eda` | Churn rate by contract, payment, tenure band, internet; the fibre-vs-price question | EDA, segmentation, visual storytelling |
| `01-feature-engineering` | Fixes the 11 blank `TotalCharges` (all tenure 0, so 0, not missing); collapses redundant levels; derived features; stratified split | Data cleaning, feature design, leakage awareness |
| `02-baseline-and-logistic` | Rule baseline; L1/L2 regularisation sweep; ROC and PR curves; odds ratios; the cost model; threshold chosen on out-of-fold predictions | Classification, regularisation, cost-sensitive evaluation |
| `03-advanced-models` | Random Forest and XGBoost with imbalance handling; 40-trial Optuna searches; reliability diagrams and isotonic recalibration; paired bootstrap; sensitivity grid | Ensembles, hyperparameter tuning, calibration, uncertainty |
| `04-survival-analysis` | Kaplan-Meier curves; log-rank tests; Cox model; Schoenfeld test and stratification; conditional remaining lifetime for every active customer | Survival analysis, censoring, model diagnostics |
| `05-customer-lifetime-value` | Survival-based, discounted 24-month CLV; risk x value action matrix; ROI by targeting strategy; break-even save rates; ranked call list | CLV, decision analysis, business communication |
| `06-churn-reasons-and-validation` | IBM's extended release of the same customers: why churners leave and how much an offer could address; our CLV against IBM's CLTV; why satisfaction and IBM's churn score are leakage; why past offers cannot measure a save rate | Data validation, leakage detection, critical reading of data |
| `07-save-rate-experiment` | Holdout test to measure the assumed save rate: minimum detectable effect from break-even, power by window, split and waves, salted-hash assignment, SRM check, pre-registered decision rule with simulated operating characteristics | Experiment design, power analysis |
| `08-sql-layer` | The customer, Kaplan-Meier, segment and call-list tables rebuilt in DuckDB SQL, each checked against the Python result | SQL, window functions, analytics engineering |

### Design decisions worth knowing

- **One cost model everywhere.** `churn/config.py` holds the assumptions (margin, offer
  cost, save rate) and the cost function, so every model is compared on identical terms.
  It follows the framework of the Fraud Detection project, with two changes: a missed
  churner is priced at *that customer's* value, and thresholds are chosen on training
  folds rather than on the test set.
- **Leakage guards in the survival model.** Tenure is the time axis, so it and
  everything derived from it (`TotalCharges`, tenure bands, charge drift) are excluded
  from the Cox covariates.
- **No SHAP.** It is covered in the Fraud Detection project; here the L1 logistic
  coefficients and Cox hazard ratios give the explanations directly.
- **The tail problem.** Few customers reach 70+ months, so each contract's baseline hazard
  is noisy there. Beyond month 60 the survival curves are extended at the hazard observed
  over months 36 to 60, and the affected predictions are flagged.

---

## Setup

### 1. Clone and install

```bash
git clone https://github.com/guiarpi/customer-churn-prediction.git
cd customer-churn-prediction

python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt   # or requirements-lock.txt for the exact versions behind the outputs
pip install -e .                  # the churn package the notebooks import
```

Python 3.11 or newer. Tests: `pip install -r requirements-dev.txt && python -m pytest`.

### 2. Kaggle credentials (optional)

```bash
# kaggle.com → Settings → API → Create New Token, then:
mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
```

Without credentials the loader uses IBM's copy of the same dataset automatically.

### 3. Run order

```
00-eda → 01-feature-engineering → 02-baseline-and-logistic → 03-advanced-models
       → 04-survival-analysis → 05-customer-lifetime-value
       → 06-churn-reasons-and-validation → 07-save-rate-experiment → 08-sql-layer
```

All notebooks live in `notebooks/`. `01` writes `data/processed/`, which every later notebook
reads. `03` loads the pinned hyperparameters from `params/tuned_params.json` and takes about a
minute; set `RETUNE = True` to re-run the Optuna searches (about five minutes). Every notebook
writes its headline numbers to `results/summary.json`. `06` downloads IBM's extended release
(Kaggle `ylchang/telco-customer-churn-1113`) with kagglehub on first use; it has no fallback mirror.

---

## Skills Demonstrated

| Area | Specifics |
|---|---|
| **Python** | pandas, scikit-learn, XGBoost, Optuna, lifelines, matplotlib, seaborn |
| **Machine Learning** | Regularisation, class imbalance, hyperparameter tuning, probability calibration, out-of-fold threshold selection, bootstrap comparison |
| **Survival Analysis** | Censoring, Kaplan-Meier, log-rank tests, Cox PH, Schoenfeld diagnostics, stratification, conditional survival |
| **CLV and Decision Analysis** | Survival-based discounted CLV, expected-value targeting, ROI and break-even analysis, sensitivity grids |
| **Business Communication** | Stakeholder findings, action matrix, ranked call list, assumptions stated and stress-tested |

---

## What I'd Do Next

- **Measure the save rate** with a randomised holdout: it is the input the results depend on most
- **Time-varying Cox model** for the add-on effects that drift with tenure
- **Parametric survival models** (Weibull, log-logistic AFT) as a principled alternative to the tail extrapolation
- **Uplift modelling**: target customers the offer *changes*, not just customers likely to leave
- **Time-stamped data** for a genuinely forward-looking validation, as done in the Fraud Detection project

---

## Related Projects

- [Fraud Detection](https://github.com/guiarpi/Fraud-Detection): PostgreSQL + ML with the cost-sensitive threshold framework this project extends
- [Olist Product Analytics](https://github.com/guiarpi/olist-product-analytics): RFM segmentation, cohort retention and A/B test design
- [Olist Data Platform](https://github.com/guiarpi/olist-data-platform): ELT pipeline with dbt and DuckDB

---

*Built as part of a data analytics portfolio. Dataset: [Kaggle Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).*
