# Future Enhancements — Customer Churn Prediction

The roadmap for bringing this project up to the standard of the rest of the portfolio
(ga4-product-analytics, cost-sensitive-fraud-detection). Each item comes from a specific gap
found in the review of 9 Dec 2026, not from generic best practice.

**Current state (2026-12-09, end of Phase 1):** Phases 0 and 1 are done (E1–E6).

**State at the review (2026-12-09):**
- Six notebooks (00 to 05) run end to end on a local venv (Python 3.12, pinned versions).
- Every headline number reproduces, except the two tree models in notebook 03, where Optuna
  finds different settings on a different machine.
- The logic lives in the notebooks and `churn_utils.py`. There are no tests and no CI, and the
  numbers in README and FINDINGS are typed by hand.

**Owner's decisions (9 Dec 2026):**
- **Data:** Telco plus IBM's extended release of the same customers.
- **Engineering:** the full ga4-level setup.
- **Deliverables:** an HTML dashboard on Pages, a DuckDB SQL layer, a save-rate experiment
  design, and planning docs with interview prep.

---

## Priority overview

| # | Enhancement | Phase | Status | Effort (hrs) | Impact | Risk | Prerequisite |
|---|---|---|---|---|---|---|---|
| E1 | Planning docs, lock file, attribution-free history | 0 | ✅ done | 2–3 | Medium | Low | — |
| E2 | Verify the IBM extended dataset | 0 | ✅ done | 1 | High | Low | — |
| E3 | `churn/` package: move notebook logic into tested modules | 1 | ✅ done | 6–8 | High | Medium | E1 |
| E4 | pytest suite on cost, survival, CLV, targeting, experiment maths | 1 | ✅ done | 4–6 | High | Low | E3 |
| E5 | Pinned tuned parameters (`params/tuned_params.json`, `RETUNE` flag) | 1 | ✅ done | 1 | Medium | Low | E3 |
| E6 | `results/summary.json` as the single source of every documented number | 1 | ✅ done | 2–3 | High | Low | E3 |
| E7 | Survival with delayed entry (left truncation from the Q3 window) | 2 | planned | 3–4 | High | Medium | E2, E3 |
| E8 | One value definition: survival-based value of a save, 24-month discounted horizon | 2 | planned | 3–4 | High | Medium | E7 |
| E9 | Survival 12-month risk for targeting; classifier as a cross-check | 2 | planned | 2–3 | High | Low | E7, E8 |
| E10 | Parametric AFT model (Weibull / log-logistic) instead of the hand-made tail | 2 | planned | 2–3 | Medium | Low | E7 |
| E11 | Sensitivity on the offer cost ÷ save rate ratio | 2 | planned | 1 | Low | Low | E8 |
| E12 | Notebook 06: churn reasons and CLV validated against IBM's CLTV | 3 | planned | 3–4 | High | Low | E2, E8 |
| E13 | DuckDB SQL layer: customers, life table, segments, call list | 3 | planned | 4–5 | Medium | Low | E3 |
| E14 | Notebook 07: experiment design for measuring the save rate | 3 | planned | 3–4 | High | Low | E8 |
| E15 | Retention dashboard on GitHub Pages (Jinja templates, ROI calculator) | 4 | planned | 6–8 | High | Medium | E6, E8 |
| E16 | `build_docs.py`: README/FINDINGS numbers filled from `summary.json`, `--check` mode | 4 | planned | 2–3 | High | Low | E6 |
| E17 | README and FINDINGS rewrite: embedded plots, limitations, fixed links | 4 | planned | 2–3 | High | Low | E15, E16 |
| E18 | CI: tests on 3.11–3.13; full notebook run + docs check | 5 | planned | 2–3 | High | Medium | E4, E16 |
| E19 | Publish: GitHub repo, Pages, profile README, prep-file milestone | 5 | planned | 1–2 | High | Low | everything above |

---

## Recommended sequence

Stop after each phase, show what changed, and wait for the owner.

**Phase 0: groundwork (E1, E2).** No analysis changes.

**Phase 1: package and tests (E3–E6).**
- The numbers must not move.
- Re-running every notebook after the refactor must reproduce the current outputs. The one
  exception is notebook 03, which switches to the pinned parameters.

**Phase 2: method fixes (E7–E11).** The numbers change here, so they change once, for
documented reasons.

**Phase 3: extensions (E12–E14).** Built on the corrected method.

**Phase 4: presentation (E15–E17).** Built from `summary.json`, so it cannot disagree with
the notebooks.

**Phase 5: CI and publish (E18, E19).**

---

## E1 — Planning docs, lock file, attribution-free history

**Why:** the plan lived only in an untracked chat prompt. The commit carries `Co-Authored-By`
and session lines, which the portfolio rules forbid. There is no record of the exact versions
behind the outputs.

| Subtask | Files |
|---|---|
| HANDOFF.md, CLAUDE.md (gitignored), this roadmap | repo root, `docs/` |
| Kickoff prompt moved to `_private/` (gitignored) | `_private/kickoff-customer-churn-prediction.md` |
| Interview prep file and `CLAUDE.local.md` pointer | outside the repo / `CLAUDE.local.md` |
| `requirements.txt` (ranges), `requirements-dev.txt`, `requirements-lock.txt` | repo root |
| Rewrite the single unpushed commit without attribution lines | git |

## E2 — Verify the IBM extended dataset ✅

**Result (9 Dec 2026), measured:**
- **Two Kaggle mirrors of IBM's sample data:**
  - `yeanzc/telco-customer-churn-ibm-dataset`: one file, 33 columns.
  - `ylchang/telco-customer-churn-1113`: the 11.1.3 release in five files (demographics,
    location, population, services, status).
- **Same customers:** both join to all 7,043 Telco customers on `customerID`.
  - Churn label, monthly charge and contract agree on 100% of rows.
  - Tenure agrees on 99.8% in the 11.1.3 services file.
- **New fields:**
  - `Churn Reason` and `Churn Category`, for churners only.
  - IBM's `CLTV` (2,003 to 6,500).
  - `Churn Score` (an IBM model output).
  - `Satisfaction Score`.
  - Referrals, offer, data usage, age and location.
- **The observation window:**
  - Every row has `Quarter = Q3`.
  - `Customer Status` is Joined 454, Stayed 4,720 or Churned 1,869.
  - So churn means *left during one quarter*, and customers who left before Q3 are not in
    the data. This drives E7.
- **Leakage:**
  - `Satisfaction Score` separates the classes almost perfectly: churners score 1–3,
    everyone else 3–5. Excluded from all models.
  - `Churn Score` is IBM's own prediction. Excluded too.
- **Licence:** unknown. Check the two Kaggle pages before publishing (E19).

## E3 — `churn/` package

**Why:** the notebooks hold all the logic, so nothing can be tested and the dashboard and SQL
layer would have to copy it.

Modules:
- `config.py`: paths, seed, every business assumption.
- `data.py`: loaders for Telco and IBM extended, cleaning, features.
- `costs.py`: moved from `churn_utils.py`.
- `survival.py`: Cox fit, tail or AFT, conditional survival, expected months.
- `clv.py`, `targeting.py`, `experiment.py`.
- `sql.py`, plus the SQL files in `sql/`.
- `results.py`.

The notebooks move to `notebooks/` and become thin: call the package, narrate, plot.

## E4 — Tests

Offline, on synthetic fixtures, with no Kaggle access.

- **Cost model:**
  - Perfect foresight beats doing nothing.
  - Targeting everyone costs n × the offer.
  - The expected-value rule depends only on offer cost ÷ save rate.
- **Survival:**
  - Conditional survival is monotone and at most 1.
  - Expected months fall within [0, horizon].
  - The tail is continuous where it joins.
- **CLV:** with S = 1, CLV equals the naive figure.
- **Break-even maths:** each figure checked.
- **Power and MDE:** checked against `statsmodels`.
- **SQL:** the life table matches lifelines Kaplan-Meier.

## E5 — Pinned tuned parameters

**Why:** the local re-run on 9 Dec gave different tree-model results from the first run:
- Random Forest: $15.7k became $15.2k.
- XGBoost: $15.6k became $15.3k.

Small floating-point differences between machines change Optuna's search path, even with a
seed. The fix:
- Save the best parameters to `params/tuned_params.json` and load them by default.
- `RETUNE = True` reruns the search.

## E6 — `results/summary.json`

**Why:** README and FINDINGS numbers are typed by hand, and they had already drifted from the
outputs after a single re-run.

- Each notebook writes its headline numbers under its own key.
- Everything that shows a number reads it from there: docs, dashboard and prep file.

## E7 — Survival with delayed entry

**Why:** the data covers customers active during Q3. A customer with tenure 40 entered
observation at about month 37; nobody who left earlier is in the data. Treating every history
as observed from month 0 biases Kaplan-Meier and Cox towards survival in the early months.

**Approach:**
- Set `entry = max(tenure − 3, 0)` and use lifelines' `entry` argument (KM and Cox).
- Compare the curves with and without it, and report the difference.
- The 454 Joined customers enter at 0.

**Open question:** how exactly to treat the quarter boundary. Document the choice in
`docs/methodology.md`.

## E8 — One value definition

**Why:**
- Notebooks 02 and 03 value a churner at 12 months × charge × margin.
- Notebook 05 multiplies a classifier score that has no time window by a 24-month CLV that
  already contains churn. That counts churn twice and mixes time windows.

**Fix:**
- The value of a save over 24 months, discounted, is
  `save_rate × m × margin × Σ disc_t · (1 − S(c+t | c))`, taken from survival alone.
- Use the same horizon in the classifier's cost model.

## E9 — Survival risk for targeting

**Change:** the targeting risk becomes the survival model's 12-month churn probability.

**New section:** the classifier stays as a cross-check, comparing the two rankings and where
they disagree.

**Threshold:** the high-risk cut-off is recomputed on the active base.

## E10 — Parametric AFT

- Fit Weibull and log-logistic AFT models with delayed entry.
- Choose by AIC and by calibration against KM.
- Use the chosen model to replace or validate the hand-made tail extrapolation beyond month
  60.

## E11 — Sensitivity on the ratio

- The expected-value rule picks the same customers whenever offer cost ÷ save rate is the
  same. For example, (20, 0.1), (40, 0.2) and (60, 0.3) all give 1,235.
- Show one curve over that ratio, with net benefit scaled, instead of the 5×4 grid.

## E12 — Notebook 06: churn reasons and CLV validation

Uses the IBM extended data:
- Churn reasons and categories by segment (contract, internet, payment).
- How many churners left for a competitor, which a retention offer can address, against
  reasons it cannot (moved, deceased).
- Our survival CLV against IBM's `CLTV`: rank correlation, the biggest disagreements, and why.
- Why `Satisfaction Score` and `Churn Score` stay out of the models.

## E13 — DuckDB SQL layer

All queries live in `sql/*.sql` and are run by `churn/sql.py`. Tables:
- `customers`
- `life_table`: Kaplan-Meier by contract in SQL, tested against lifelines.
- `segments`
- `call_list`

This ties the project to the analytics-engineering work in olist-data-platform.

## E14 — Notebook 07: save-rate experiment

Cross-references olist-product-analytics notebook 03:
- **Hypotheses and metrics:** primary metric 90-day retention of contacted versus held-out
  churn-risk customers, plus guardrails.
- **Minimum detectable effect:** set from the break-even save rate.
- **Power:** the sample size needed on the call list. Feasibility may be the finding.
- **Execution:** randomisation by salted hash, an SRM check, a decision rule fixed before
  launch, no peeking.
- **Next step:** a short note on uplift modelling.

## E15 — Retention dashboard

`build_dashboard.py` builds `docs/dashboard.html` from Jinja templates and `summary.json`.
Never hand-edit the output. Contents:
- KPI tiles.
- KM curves by contract.
- Risk vs value scatter.
- ROI calculator: offer-cost and save-rate sliders computed in the browser from an anonymised
  per-customer JSON with no customer IDs.
- Call-list preview.

## E16 — `build_docs.py`

- README and FINDINGS carry tokens that are filled from `summary.json`.
- `--check` fails if the committed docs differ from what the current results would produce.

## E17 — README and FINDINGS rewrite

- **Images:** a hero image and 2–3 embedded plots.
- **Limitations:** the snapshot and Q3 window, the assumed economics, the tail.
- **Links to fix:**
  - `Fraud-Detection` becomes `cost-sensitive-fraud-detection`.
  - Add GA4 and Olist.
- **FINDINGS recommendation 3:**
  - It says 285 high-risk, low-value customers aren't worth an offer.
  - The expected-value rule skips only 39 of them.
  - Rewrite it from the new numbers.

## E18 — CI

**`tests.yml`:** pyflakes and pytest on Python 3.11–3.13, on every push and PR.

**`run-notebooks.yml`:** manual and weekly.
- Data comes from the IBM mirror, with no Kaggle secrets.
- Runs every notebook, then `build_docs.py --check`.

**Proof:** break a test on purpose, confirm CI fails, then restore it.

## E19 — Publish

**Before publishing:**
- Check the licence of both Kaggle mirrors.
- Run a secret scan.
- Confirm nothing from `data/`, `_private/` or CSV outputs is staged.

**With the owner's approval:**
- Create the GitHub repo and push.
- Enable Pages.

**Then:**
- Add the project to the profile README and `Portfolio Reference/GitHub_Profile_README.md`.
- Check the Fraud README's related-projects link.
- Run workflow C on the prep file.

---

## Explicitly out of scope

- **A different, dated dataset (e.g. KKBox):** considered and declined on 9 Dec 2026.
  Telco plus IBM extended is the scope.
- **SHAP:** already covered in cost-sensitive-fraud-detection. Coefficients and hazard ratios
  explain this model directly.
- **Deep learning or AutoML:** nothing suggests non-linear structure the current models miss.
  Tuned trees tie logistic regression in dollars.
- **Real-time scoring or an API:** the project is a decision analysis, not a service.
- **Power BI:** the HTML dashboard covers it.
