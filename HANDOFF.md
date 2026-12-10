# Handoff — Customer churn prediction

**For:** any agent or person picking up this repo.

**As of:** 10 Dec 2026. All phases (0–5, E1–E19) are done. The repo is public, the dashboard is live and CI is green.

Read this first, then `CLAUDE.md` (local and gitignored: conventions and commands), then
`docs/future_enhancements.md` (the roadmap, E1–E19). Section 5 is the agreed to-do list, in
order.

---

## 1 · Current state

| Item | State |
|---|---|
| Branch | `main`, pushed to https://github.com/guiarpi/customer-churn-prediction (public). Dashboard: https://guiarpi.github.io/customer-churn-prediction/ (Pages from `/docs`) |
| Notebooks | `notebooks/00–08` run end to end (10 Dec 2026, Python 3.12.6, `venv/`, `pip install -e .`). They import the `churn/` package; 03 takes about 1 minute with pinned parameters. 06 needs the IBM extended release (kagglehub, no fallback mirror) |
| Reproducibility | Deterministic on this machine apart from random-forest PR-AUC in the fifth decimal (see §6): full runs give an otherwise identical `summary.json`. Across machines, the tree models (RF, XGBoost) still differ by a few hundred dollars even with pinned parameters: currently RF $15.4k and XGB $15.3k, against $15.7k and $15.6k in the first cloud run. Logistic regression, survival and CLV numbers match the first run exactly |
| Data | Kaggle `blastchar/telco-customer-churn` via kagglehub (IBM GitHub mirror as fallback). IBM extended release (`ylchang/telco-customer-churn-1113`) loaded by `data.load_extended()` and cached in `data/ibm_extended/`; used only in notebook 06 |
| Tests / CI | 61 pytest tests, offline, a few seconds (the dashboard test skips without `data/processed/`), plus pyflakes. Workflows in `.github/workflows/`: `tests.yml` (3.11–3.13, pytest, pyflakes, `build_docs.py --check`) and `run-notebooks.yml` (weekly/manual full re-run, compared with `ci/compare_summary.py`). Both green on GitHub (10 Dec 2026); a deliberately broken test was shown to fail CI |
| Docs numbers | README and FINDINGS are generated from `templates/*.md.j2` and `results/summary.json` by `build_docs.py`; never edit them by hand. `build_docs.py --check` (and a test) fails on drift or on a claim the numbers no longer support |
| Dashboard | `docs/index.html`, built by `build_dashboard.py` (needs `data/processed/`). Self-contained, no customer IDs. Hero image `docs/assets/dashboard-preview.png` is a cropped screenshot (see §6). Live on Pages |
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
| 10 Dec 2026 | Published: public repo, Pages, topics, profile README; CI proven on GitHub; tree tolerances reshaped after the first Linux run | see git log |
| 10 Dec 2026 | Phase 5 (CI): `tests.yml`, `run-notebooks.yml`, `ci/compare_summary.py`; licence check; history secret scan clean | see git log |
| 10 Dec 2026 | Phase 4: `build_docs.py` + templates + claim checks; `build_dashboard.py` → `docs/index.html`; README and FINDINGS rewritten; recorded overlap bug in notebook 05 fixed | see git log |
| 10 Dec 2026 | Phase 3: notebook 06 (churn reasons, CLTV, leakage, past offers), DuckDB SQL layer + notebook 08, `churn/experiment.py` + notebook 07 (save-rate holdout design); `p_churn_3m`/`6m` added to the survival outputs; headline numbers of 00–05 unchanged | see git log |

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
| 10 Dec 2026 | IBM's CLTV is reported as *not* validating our CLV, rather than forced into a validation | It tracks tenure, not future margin (Spearman 0.19 with our CLV) |
| 10 Dec 2026 | Experiment primary metric: 12-month churn, intention to treat (not 90-day retention as planned) | Over 3 months the list has too few churners: about 7 waves to detect break-even |
| 10 Dec 2026 | Reason buckets (offer can address / service fix / unknown / cannot be prevented) are a stated judgement in `data.REASON_BUCKETS` | IBM gives categories, not what an offer can change |

---

## 5 · Next steps, in order

All phases are done: 0 (E1, E2), 1 (E3–E6), 2 (E7–E11), 3 (E12–E14), 4 (E15–E17) and 5 (E18, E19).

The roadmap is complete. Optional next steps, none started:
1. Run the save-rate experiment (needs a real campaign), then replace the assumed save rate in `churn/config.py` and re-run 02–08.
2. Uplift modelling on the randomised data.
3. Time-varying Cox for the add-on effects that drift with tenure.

**Always, after any of the above:**
- Re-run the affected notebooks.
- Regenerate `summary.json`, then `python build_docs.py` and `python build_dashboard.py`.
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
models. Exact comparison only works for the logistic regression, survival and CLV sections. On GitHub's Linux runner (10 Dec 2026)
XGBoost's threshold moved from 0.21 to 0.24 (615 customers flagged, not 677); the tie with logistic regression held. `ci/compare_summary.py`
gives tree values tolerances on each quantity's scale and re-runs the claim checks on the fresh results.

**Test-set and active-base campaign figures are not comparable.** Notebooks 02–03 price test-set churners as leaving *now*,
which recovers the full 24-month value. Notebook 05 prices active customers by their expected loss over
24 months. That is why "target everyone" is +$22k on the test set and −$169k on the active base.

**Check every number quoted in narrative against the output.** In Phase 2 two drafted claims were wrong
and were corrected before committing: "risk and value are positively related" (r = +0.06) and "$26 a head".

**Random-forest PR-AUC can wobble in the fifth decimal on the same machine.** Seen on 10 Dec 2026:
0.654809 against 0.654855, with every dollar figure identical. scikit-learn's forest predicts with threads
(`n_jobs=-1`) and sums tree outputs in no fixed order, which can flip near-tied scores. The committed value
was kept. Fix if it matters: `set_params(n_jobs=1)` before `predict_proba`. The CI tolerance (E18) covers it.

**Regenerating the hero image.** Headless Chrome follows the Mac's dark mode; force the light theme with
`--blink-settings=preferredColorScheme=1`, e.g. `"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new
--hide-scrollbars --blink-settings=preferredColorScheme=1 --virtual-time-budget=4000 --window-size=1280,2000
--screenshot=shot.png file://$PWD/docs/index.html`, then crop to the KPI row and the calculator (box 60,20,1220,1060).

**A loop variable overwrote a recorded value (fixed 10 Dec 2026).** Notebook 05's call-list loop reused `k`, so the
classifier overlap was recorded as 1.40 instead of 0.68. Phase 4's generated docs would have quoted it. Read every
summary value once before a template uses it.

**IBM's `Offer` column is not an experiment.** Offers A–E map one-to-one onto tenure bands, so churn by
offer is churn by tenure. Never present it as an offer effect.

**Narrative drafts were wrong three more times in Phase 3,** and caught by checking against output: "a later
quarter's snapshot" (not established), "even twice the assumed save rate would be missed" (the 3-month MDE is
46%), and churn levels inflated because "the data miss earlier leavers" (that is the rejected E7 reading; the
caveat is IBM over-sampling churners). Keep checking every sentence against the printed numbers.

**Kaggle downloads work without credentials.** Both datasets download anonymously through kagglehub (tested
10 Dec 2026 with an empty config dir and cache), which is why CI needs no secrets. If Kaggle ever requires a
login, the main file still falls back to IBM's mirror, but notebook 06 would fail in CI.

**Python 3.11 is not installed on the owner's Mac.** The venv uses 3.12, while the README says
3.11+.

---

## 7 · Where things live

| What | Where |
|---|---|
| Notebooks | `notebooks/` (run from there; they import the installed `churn` package) |
| Shared code | `churn/`: config (all assumptions), data, costs, survival, targeting, experiment, sql, models, results, report, dashboard, plotting |
| SQL | `sql/01–04_*.sql`, run in order by `churn/sql.py`; DuckDB file `data/processed/churn.duckdb` (gitignored) |
| Tests | `tests/` (pytest; synthetic fixtures in `conftest.py`) |
| Pinned hyperparameters | `params/tuned_params.json` (03 rewrites it only with `RETUNE = True`) |
| Headline numbers | `results/summary.json`: one section per notebook (eda, features, logistic, models, survival, clv, ibm_extended, experiment, sql) |
| Plots | `plots/` (tracked) |
| Raw and processed data | `data/` (gitignored, regenerated) |
| IBM extended data | `data/ibm_extended/` (3 of the 5 xlsx files, copied from the kagglehub cache of `ylchang/telco-customer-churn-1113`) |
| Generated documents | `templates/` (README, FINDINGS, dashboard) → `build_docs.py` (README.md, FINDINGS.md), `build_dashboard.py` (docs/index.html); formatting and claim checks in `churn/report.py`, dashboard data in `churn/dashboard.py` |
| CI | `.github/workflows/` (tests, run-notebooks); `ci/compare_summary.py` (tolerances) |
| Roadmap | `docs/future_enhancements.md` |
| Method and reasoning | `docs/methodology.md` |
| Original kickoff prompt | `_private/kickoff-customer-churn-prediction.md` (gitignored) |
| Interview prep | `~/Documents/Claude/Career Development/Portfolio Reference/ChurnPrediction_InterviewPrep.md` |
