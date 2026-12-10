# Future Enhancements — Customer Churn Prediction

The roadmap for bringing this project up to the standard of the rest of the portfolio
(ga4-product-analytics, cost-sensitive-fraud-detection). Each item comes from a specific gap
found in the review of 9 Dec 2026, not from generic best practice.

**Current state (2026-12-09, end of Phase 2):** Phases 0–2 are done (E1–E11). The method is now consistent end to end (see `docs/methodology.md`); README and FINDINGS still carry the pre-Phase-2 numbers until Phase 4.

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
| E7 | Test the "left during Q3" reading (delayed entry): rejected, full history kept | 2 | ✅ done | 3–4 | High | Medium | E2, E3 |
| E8 | One value definition: survival-based value of a save, 24-month discounted horizon | 2 | ✅ done | 3–4 | High | Medium | E7 |
| E9 | Survival risk and value at risk for targeting; classifier as a cross-check | 2 | ✅ done | 2–3 | High | Low | E7, E8 |
| E10 | Parametric AFT models (Weibull / log-logistic / log-normal) as a check on the hand-made tail | 2 | ✅ done | 2–3 | Medium | Low | E7 |
| E11 | Sensitivity on the offer cost ÷ save rate ratio | 2 | ✅ done | 1 | Low | Low | E8 |
| E12 | Notebook 06: churn reasons and CLV validated against IBM's CLTV | 3 | ✅ done | 3–4 | High | Low | E2, E8 |
| E13 | DuckDB SQL layer: customers, life table, segments, call list | 3 | ✅ done | 4–5 | Medium | Low | E3 |
| E14 | Notebook 07: experiment design for measuring the save rate | 3 | ✅ done | 3–4 | High | Low | E8 |
| E15 | Retention dashboard on GitHub Pages (Jinja templates, ROI calculator) | 4 | ✅ done | 6–8 | High | Medium | E6, E8 |
| E16 | `build_docs.py`: README/FINDINGS numbers filled from `summary.json`, `--check` mode | 4 | ✅ done | 2–3 | High | Low | E6 |
| E17 | README and FINDINGS rewrite: embedded plots, limitations, fixed links | 4 | ✅ done | 2–3 | High | Low | E15, E16 |
| E18 | CI: tests on 3.11–3.13; full notebook run + docs check | 5 | ✅ done | 2–3 | High | Medium | E4, E16 |
| E19 | Publish: GitHub repo, Pages, profile README, prep-file milestone | 5 | ✅ done | 1–2 | High | Low | everything above |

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

## E7 — Test the "left during Q3" reading ✅ (outcome: rejected)

**Plan:** the 11.1.3 release labels everyone `Quarter = Q3`, so the plan was to add delayed
entry (`entry = tenure − 3`).

**Result (notebook 04, Step 7, 9 Dec 2026):** the literal reading implies a 9.5% monthly
churn rate and a 3-month median lifetime. The tenure mix of the base rules it out: it holds
about 65% as many sixth-year customers as first-year ones. Delayed entry predicts about 1%;
full history predicts about 72%.

**Decision:**
- Keep full history.
- Document that absolute churn levels are probably inflated (the sample over-represents
  churners), while rankings are robust.
- The test stays in the notebook as evidence.

## E8 — One value definition

**Why:**
- Notebooks 02 and 03 value a churner at 12 months × charge × margin.
- Notebook 05 multiplies a classifier score that has no time window by a 24-month CLV that
  already contains churn. That counts churn twice and mixes time windows.

**Fix:**
- The value of a save over 24 months, discounted, is
  `save_rate × m × margin × Σ disc_t · (1 − S(c+t | c))`, taken from survival alone.
- Use the same horizon in the classifier's cost model.

## E9 — Survival risk for targeting ✅

**Decision rule:** `save_rate × VaR > offer_cost`, with VaR taken from the survival model.

**Matrix:**
- Risk axis: 24-month churn probability, cut at 50%.
- Value axis: full value (worth if kept), cut at the median.

**Classifier cross-check (notebook 05, Step 6):**
- Rank correlation with the survival risk is 0.80.
- Weighted by value, 72% of its top 834 customers overlap with the expected-value list.
- On its own threshold, the classifier earns $11.0k against $30.8k.

## E10 — Parametric AFT ✅ (outcome: validates, does not replace)

**Models compared (notebook 04, Step 8):** Weibull, log-logistic and log-normal AFT.

**The best by AIC (log-normal):**
- ranks customers as well as Cox (test concordance 0.854 against 0.855);
- fits contract types worse (one-year at month 72: 0.82 predicted against 0.59 observed);
- expects the same average value at risk across the active base, with rank correlation 0.91.

**Decision:** stratified Cox plus the tail extension stays. The extension is the more
conservative of the two.

## E11 — Sensitivity on the ratio

- The expected-value rule picks the same customers whenever offer cost ÷ save rate is the
  same. For example, (20, 0.1), (40, 0.2) and (60, 0.3) all give 1,235.
- Show one curve over that ratio, with net benefit scaled, instead of the 5×4 grid.

## E12 — Notebook 06: churn reasons and CLV validation ✅

Uses the IBM extended data:
- Churn reasons and categories by segment (contract, internet, payment).
- How many churners left for a competitor, which a retention offer can address, against
  reasons it cannot (moved, deceased).
- Our survival CLV and value at risk against IBM's `CLTV`: rank correlation, the biggest disagreements, and why.
- Why `Satisfaction Score` and `Churn Score` stay out of the models.

**Outcome (10 Dec 2026).** `data.load_extended()` caches the release in `data/ibm_extended/`.
- The join is clean: every ID matches; churn and monthly charges agree on every row.
  Contract differs for 265 active customers (month-to-month in Telco, longer in IBM).
- About 56% of churners leave over price or to a competitor, which an offer could address;
  about a third over service. The classifier cannot tell the reasons apart.
- IBM's CLTV tracks tenure, not future margin (Spearman with our CLV 0.19), so it cannot
  validate ours. Reported as a finding, not a validation.
- Satisfaction and IBM's churn score separate churners almost perfectly: leakage, confirmed.
- New finding: IBM's `Offer` column is a tenure band (A to E with no overlap), so past
  offers say nothing about the save rate. This motivates E14.

## E13 — DuckDB SQL layer ✅

All queries live in `sql/*.sql` and are run by `churn/sql.py`. Tables:
- `customers`
- `life_table`: Kaplan-Meier by contract in SQL, tested against lifelines.
- `segments`
- `call_list`

This ties the project to the analytics-engineering work in olist-data-platform.

**Outcome (10 Dec 2026).** Four SQL files, `churn/sql.py`, notebook 08 and six tests. The SQL
Kaplan-Meier matches lifelines to about 1e-15 on the real data; the segment table and call
list reproduce notebook 05 exactly. Assumptions reach SQL as DuckDB variables, so they still
live only in `churn/config.py`. Also adds a `churn_by_segment` table with `ROLLUP` subtotals.

## E14 — Notebook 07: save-rate experiment ✅

Cross-references olist-product-analytics notebook 03:
- **Hypotheses and metrics:** primary metric 90-day retention of contacted versus held-out
  churn-risk customers, plus guardrails.
- **Minimum detectable effect:** set from the break-even save rate.
- **Power:** the sample size needed on the call list. Feasibility may be the finding.
- **Execution:** randomisation by salted hash, an SRM check, a decision rule fixed before
  launch, no peeking.
- **Next step:** a short note on uplift modelling.

**Outcome (10 Dec 2026).** `churn/experiment.py` (power, sample size, minimum detectable save
rate, salted-hash assignment, SRM check, readout) with tests; notebook 07; `p_churn_3m` and
`p_churn_6m` added to the survival outputs.
- The planned 90-day metric was dropped: over 3 months the list has too few churners, and the
  test would need about 7 waves to detect break-even. The primary metric is 12-month churn,
  intention to treat.
- Feasibility is the finding: one wave of the 834-customer list cannot detect the break-even
  save rate (18.6%) at any window or split.
- Recommended: 12-month window, three quarterly waves, 80% treated. Decision after about
  18 months. If the model's churn levels are inflated, re-power after the first readout.
- The decision rule (scale, stop, or extend) is fixed before launch, and its operating
  characteristics are simulated.

## E15 — Retention dashboard ✅

`build_dashboard.py` builds `docs/dashboard.html` from Jinja templates and `summary.json`.
Never hand-edit the output. Contents:
- KPI tiles.
- KM curves by contract.
- Risk vs value scatter.
- ROI calculator: offer-cost and save-rate sliders computed in the browser from an anonymised
  per-customer JSON with no customer IDs.
- Call-list preview.

**Outcome (10 Dec 2026).** `build_dashboard.py` writes `docs/index.html` (so Pages serves it at
the site root, not `docs/dashboard.html`) from `templates/dashboard.html.j2`, `summary.json`
and the SQL layer's tables. The page is self-contained (180 KB, no CDN, no customer IDs),
with light and dark themes and a data table under every chart. The calculator reproduces all
seven offer-cost × save-rate scenarios of notebook 05 exactly. `--check` and a test catch drift.

## E16 — `build_docs.py` ✅

- README and FINDINGS carry tokens that are filled from `summary.json`.
- `--check` fails if the committed docs differ from what the current results would produce.

**Outcome (10 Dec 2026).** Rather than tokens inside the documents, README and FINDINGS are
rendered from `templates/*.md.j2` (`churn/report.py`; Jinja with strict undefined values, so
a missing number fails the build). A second guard, `report.claim_checks()`, tests the wording
against the numbers ("a tie", "most leavers", "one wave cannot detect break-even"), so a re-run
that flips a verdict fails the build instead of leaving old prose in place. A pytest test runs
both checks.

## E17 — README and FINDINGS rewrite ✅

- **Images:** a hero image and 2–3 embedded plots.
- **Limitations:** the snapshot and Q3 window, the assumed economics, the tail.
- **Links to fix:**
  - `Fraud-Detection` becomes `cost-sensitive-fraud-detection`.
  - Add GA4 and Olist.
- **FINDINGS recommendation 3:**
  - It says 285 high-risk, low-value customers aren't worth an offer.
  - The expected-value rule skips only 39 of them.
  - Rewrite it from the new numbers.

**Outcome (10 Dec 2026).** Both rewritten on the Phase 2–3 numbers, with the dashboard
screenshot as the hero, a limitations section and fixed links (cost-sensitive-fraud-detection,
ga4-product-analytics, olist). Recommendation 3 now names the 76 high-risk customers below
the expected-value line, not 285. The headline recommendation changed: make the offer with a
20% holdout to measure the save rate, rather than "priority first, widen later". Plots were
not embedded beyond the hero; the dashboard carries the charts.

## E18 — CI

**`tests.yml`:** pyflakes and pytest on Python 3.11–3.13, on every push and PR.

**`run-notebooks.yml`:** manual and weekly.
- Data comes from the IBM mirror, with no Kaggle secrets.
- Runs every notebook, then `build_docs.py --check`.

**Proof:** break a test on purpose, confirm CI fails, then restore it.

**Outcome (10 Dec 2026), before the first push.**
- `tests.yml` runs pyflakes, pytest and `build_docs.py --check`. Simulated on a fresh Python
  3.13 environment from `requirements.txt`: 61 passed, 1 skipped (the dashboard test, which
  needs `data/processed/`). Python 3.11 is not installed locally, so its first check is on GitHub.
- `run-notebooks.yml` re-runs 00–08, compares the fresh `summary.json` with the committed one
  (`ci/compare_summary.py`: relative 1e-4, Random Forest and XGBoost within 5%) and builds the
  dashboard. Simulated in a clean copy with no Kaggle credentials and an empty cache:
  kagglehub downloads both datasets anonymously, so notebook 06 runs in CI too, and all 827
  values reproduce.
- On GitHub: `tests.yml` passed on 3.11, 3.12 and 3.13. A deliberately broken test on a
  throwaway branch failed on all three. The first `run-notebooks.yml` run failed on 7 of 827
  values, all XGBoost (threshold 0.21 → 0.24 on Linux, the tie still holding), so tree values
  now get tolerances on each quantity's scale and the claims are re-checked; the re-run passed.

## E19 — Publish ✅

**Outcome (10 Dec 2026).** Public repo created and pushed; Pages serves the dashboard from
`/docs` at https://guiarpi.github.io/customer-churn-prediction/; topics set; the project added to
the profile README. The Fraud README's link now resolves.


**Before publishing:**
- Check the licence of both Kaggle mirrors.
  - Checked 10 Dec 2026 through Kaggle's API. Telco: "Data files © Original Authors" (IBM
    sample data). Extended release: "Other (specified in description)", but the description
    states no terms, only a link to IBM's community post. Neither grants an open licence. The
    repo never redistributes the raw files. The dashboard embeds rounded per-customer values
    derived from them (no IDs), which is the one point to weigh before publishing.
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
