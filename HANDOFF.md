# Handoff — Customer churn prediction

**For:** any agent or person picking up this repo.

**As of:** 9 Dec 2026. Phases 0 and 1 are done; Phase 2 (method fixes) is next.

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
| Docs numbers | `results/summary.json` holds every headline number (E6). README and FINDINGS are still typed by hand until E16, and their RF/XGBoost figures ($15.7k / $15.6k, "about $200") are stale |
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

---

## 4 · Decisions (with the owner)

| Date | Decision | Why |
|---|---|---|
| 9 Dec 2026 | Data: Telco + IBM extended release; no second dataset | Adds churn reasons and an external CLTV to validate against, at little cost |
| 9 Dec 2026 | Engineering: the full ga4-level setup (package, tests, CI, lock file, numbers generated from results) | Brings the repo up to the portfolio standard |
| 9 Dec 2026 | Extra deliverables: Pages dashboard, DuckDB SQL layer, save-rate experiment design, planning docs + prep file | Owner's choice |
| 9 Dec 2026 | Logistic regression stays the classifier | Ties the tuned trees in dollars, is calibrated and is explainable |
| 9 Dec 2026 | Survival gets delayed entry (E7) | The 11.1.3 release shows churn = left during Q3; earlier leavers are missing |

---

## 5 · Next steps, in order

Phases 0 (E1, E2) and 1 (E3–E6) are done.

1. **Phase 2 (E7–E11):** delayed entry, one value definition, survival risk for targeting, AFT,
   ratio sensitivity.
2. **Phase 3 (E12–E14):** churn reasons and CLTV, the SQL layer, the experiment notebook.
3. **Phase 4 (E15–E17):** dashboard, `build_docs.py`, README and FINDINGS rewrite.
4. **Phase 5 (E18–E19):** CI, then publish (licence check, secret scan, owner's approval).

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
| Original kickoff prompt | `_private/kickoff-customer-churn-prediction.md` (gitignored) |
| Interview prep | `~/Documents/Claude/Career Development/Portfolio Reference/ChurnPrediction_InterviewPrep.md` |
