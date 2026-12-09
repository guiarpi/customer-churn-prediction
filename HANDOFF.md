# Handoff — Customer churn prediction

**For:** any agent or person picking up this repo.

**As of:** 9 Dec 2026. Phases 0–2 are done; Phase 3 (extensions) is next.

Read this first, then `CLAUDE.md` (local and gitignored: conventions and commands), then
`docs/future_enhancements.md` (the roadmap, E1–E19). Section 5 is the agreed to-do list, in
order.

---

## 1 · Current state

| Item | State |
|---|---|
| Branch | `main`, local only, **not pushed**: the GitHub repo does not exist yet |
| Notebooks | `notebooks/00–05` run end to end (9 Dec 2026, Python 3.12.6, `venv/`, `pip install -e .`). They import the `churn/` package; 03 takes about 1 minute with pinned parameters |
| Reproducibility | Deterministic on this machine: two full runs give an identical `summary.json`. Across machines, the tree models (RF, XGBoost) still differ by a few hundred dollars even with pinned parameters: currently RF $15.4k and XGB $15.3k, against $15.7k and $15.6k in the first cloud run. Logistic regression, survival and CLV numbers match the first run exactly |
| Data | Kaggle `blastchar/telco-customer-churn` via kagglehub (IBM GitHub mirror as fallback). IBM extended release verified (E2) and cached by kagglehub, not yet wired into the code (E7, E12) |
| Tests / CI | 34 pytest tests, offline, about 1.5 s (`python -m pytest`), plus `pyflakes churn tests`. Each key function was deliberately broken and the tests caught it. No CI yet (E18) |
| Docs numbers | `results/summary.json` holds every headline number (E6). **README and FINDINGS are stale:** they still show the pre-Phase-2 figures ($15.9k, $68.2k, 1,235 customers, 170% ROI, and the old recommendation 3). They get regenerated from `summary.json` in Phase 4 (E16, E17). Do not publish before then |
| Dashboard | None yet (E15) |
| Prep file | `Portfolio Reference/ChurnPrediction_InterviewPrep.md` (outside the repo) |

---

## 2 · Rules (non-negotiable)

**Git**
- **Ask before** every commit, push, force push, history rewrite and file deletion.
- One concern per commit.
- **No attribution** in commit messages or PRs: no `Co-Authored-By`, no session links, no
  "Generated with".

**Numbers**
- Numbers in prose come from the run, never typed by hand.
- Each assumption is labelled *assumed*, never presented as measured.
- **Investigate before changing a claim.** Keep each verdict's certainty: a tie stays a tie.

**Leakage and privacy**
- **Leakage guards:**
  - `tenure` is the survival time axis, so it, `TotalCharges`, `tenure_band` and
    `charge_drift` never enter the Cox covariates.
  - `Satisfaction Score` and `Churn Score` (IBM extended) never enter any model.
- **Never commit data:** `data/`, CSV and parquet files are gitignored. The dashboard export
  must not contain customer IDs.

**Process**
- **Stop after each phase,** show what changed, and wait for the owner.
- Career and interview material stays outside the repo. `_private/` is gitignored.

---

## 3 · What was done

| When | What | Commit |
|---|---|---|
| 24 Sep 2026 | Six notebooks, `churn_utils.py`, README, FINDINGS, 18 plots (built in a cloud session) | `e9fdb38` |
| 9 Dec 2026 | Review: method issues in 05, missing scaffolding, broken links, the repo not on GitHub | — |
| 9 Dec 2026 | Local venv. Full re-run: everything reproduces except 03's tree models | uncommitted |
| 9 Dec 2026 | E2: IBM extended data verified (same 7,043 customers; Q3 window; leakage columns found) | — |
| 9 Dec 2026 | Replan agreed: E1–E19 in `docs/future_enhancements.md` | `957d24d` |
| 9 Dec 2026 | Phase 1: `churn/` package, 34 tests, pinned tuning parameters, `summary.json`; notebooks moved to `notebooks/` and rewired; logistic regression seeded | see git log |
| 9 Dec 2026 | Phase 2: one 24-month discounted value horizon; survival-based value at risk; survival risk for targeting with the classifier as a cross-check; Q3 delayed-entry reading tested and rejected; AFT check; ratio sensitivity; `docs/methodology.md` | see git log |

---

## 4 · Decisions (with the owner)

| Date | Decision | Why |
|---|---|---|
| 9 Dec 2026 | Data: Telco + IBM extended release; no second dataset | Adds churn reasons and an external CLTV to validate against, at little cost |
| 9 Dec 2026 | Engineering: the full ga4-level setup (package, tests, CI, lock file, numbers generated from results) | Brings the repo up to the portfolio standard |
| 9 Dec 2026 | Extra deliverables: Pages dashboard, DuckDB SQL layer, save-rate experiment design, planning docs + prep file | Owner's choice |
| 9 Dec 2026 | Logistic regression stays the classifier | Ties the tuned trees in dollars, is calibrated and is explainable |
| 9 Dec 2026 | ~~Survival gets delayed entry (E7)~~ **Reversed the same day:** full history kept | Tested in notebook 04, Step 7: the tenure mix of the base rules the literal Q3 reading out by a factor of about 65. Absolute churn levels are caveated instead |
| 9 Dec 2026 | One value horizon: 24 months discounted at 10%; a save lasts the horizon | Notebooks 02–03 used 12 months and 05 used 24; the save rate now reads "kept for 24 months" |
| 9 Dec 2026 | Targeting uses survival value at risk (`save_rate × VaR > offer`); the classifier is a cross-check | The old `p_classifier × save × CLV` double-counted churn and mixed horizons |
| 9 Dec 2026 | Matrix axes: 24-month risk (cut 50%) × full value (cut at the median) | CLV on the value axis shares a component with risk |
| 9 Dec 2026 | Stratified Cox + tail extension stays; AFT is a documented check | Log-normal AFT fits contract types worse; same average value at risk |

---

## 5 · Next steps, in order

Phases 0 (E1, E2), 1 (E3–E6) and 2 (E7–E11) are done.

1. **Phase 3 (E12–E14):** churn reasons and CLTV, the SQL layer, the experiment notebook.
2. **Phase 4 (E15–E17):** dashboard, `build_docs.py`, README and FINDINGS rewrite.
3. **Phase 5 (E18–E19):** CI, then publish (licence check, secret scan, owner's approval).

**Always, after any of the above:**
- Re-run the affected notebooks.
- Regenerate `summary.json` and the docs.
- Update this file.
- Update the prep file (status block and log).

---

## 6 · Pitfalls already hit

**lifelines stratified Cox reorders rows.** It groups rows by stratum, so predictions come
back out of order. Always re-align with `.reindex(index)` or index the columns by customer.
Notebook 04 already does this.

**Partial hazard ignores contract.** In the stratified model it leaves out the contract
baseline, so concordance must use `predict_expectation`.

**Class-weighted trees are badly calibrated.** Mean prediction is about 0.40 against a true
rate of 0.265, so recalibrate them (isotonic) before using the probabilities as
probabilities.

**Optuna is not reproducible across machines,** even with a seeded sampler. Pin the results
(E5).

**kagglehub prints a progress bar into notebook output.** It happens on the first download;
the cached copy is quiet. Re-run 00 after the cache exists before committing outputs.

**Contract labels differ between releases.** The 11.1.3 release writes `Month-to-Month`,
`One Year` and `Two Year`, while Telco writes `Month-to-month`. Normalise before joining.

**Logistic regression with `solver="saga"` needs `random_state`.** saga shuffles the data, so without
a seed every run differs in the fourth decimal (found 9 Dec 2026). `models.make_lr()` and the notebook
02 sweep are seeded, and a test guards it.

**Tree models don't reproduce bit-for-bit across machines,** even with pinned parameters and seeds:
RF and XGBoost savings moved by $250–$350 between the cloud run and this Mac. When CI re-runs the
notebooks (E18), compare its `summary.json` with the committed one *with a tolerance* for the tree
models. Exact comparison only works for the logistic regression, survival and CLV sections.

**Test-set and active-base campaign figures are not comparable.** Notebooks 02–03 price test-set churners as leaving *now*,
which recovers the full 24-month value. Notebook 05 prices active customers by their expected loss over
24 months. That is why "target everyone" is +$22k on the test set and −$169k on the active base.

**Check every number quoted in narrative against the output.** In Phase 2 two drafted claims were wrong
and were corrected before committing: "risk and value are positively related" (r = +0.06) and "$26 a head".

**Python 3.11 is not installed on the owner's Mac.** The venv uses 3.12, while the README says
3.11+.

---

## 7 · Where things live

| What | Where |
|---|---|
| Notebooks | `notebooks/` (run from there; they import the installed `churn` package) |
| Shared code | `churn/`: config (all assumptions), data, costs, survival, targeting, models, results, plotting |
| Tests | `tests/` (pytest; synthetic fixtures in `conftest.py`) |
| Pinned hyperparameters | `params/tuned_params.json` (03 rewrites it only with `RETUNE = True`) |
| Headline numbers | `results/summary.json`: one section per notebook (eda, features, logistic, models, survival, clv) |
| Plots | `plots/` (tracked) |
| Raw and processed data | `data/` (gitignored, regenerated) |
| IBM extended data | kagglehub cache: `ylchang/telco-customer-churn-1113` (5 files) and `yeanzc/telco-customer-churn-ibm-dataset` |
| Roadmap | `docs/future_enhancements.md` |
| Method and reasoning | `docs/methodology.md` |
| Original kickoff prompt | `_private/kickoff-customer-churn-prediction.md` (gitignored) |
| Interview prep | `~/Documents/Claude/Career Development/Portfolio Reference/ChurnPrediction_InterviewPrep.md` |
