# Handoff — Customer churn prediction

**For:** any agent or person picking up this repo.

**As of:** 9 Dec 2026. Phase 0 (groundwork) is in progress.

Read this first, then `CLAUDE.md` (local and gitignored: conventions and commands), then
`docs/future_enhancements.md` (the roadmap, E1–E19). Section 5 is the agreed to-do list, in
order.

---

## 1 · Current state

| Item | State |
|---|---|
| Branch | `main`. One local commit (`e9fdb38`), **not pushed**: the GitHub repo does not exist yet |
| Notebooks | 00–05 run end to end locally (9 Dec 2026, Python 3.12.6, `venv/`, pinned `requirements.txt`) |
| Reproducibility | 00, 01, 02, 04, 05 reproduce the committed numbers. 03's tree models do not: Optuna takes a different path on another machine (RF $15.7k → $15.2k, XGB $15.6k → $15.3k). Fixed by E5 |
| Data | Kaggle `blastchar/telco-customer-churn` via kagglehub (IBM GitHub mirror as fallback). IBM extended release verified (E2) and cached by kagglehub, not yet wired into the code |
| Tests / CI | None yet (E4, E18) |
| Docs numbers | Typed by hand in README and FINDINGS. 03's rows are stale after the re-run. Being replaced by `summary.json` + `build_docs.py` (E6, E16) |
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
| 9 Dec 2026 | Replan agreed: E1–E19 in `docs/future_enhancements.md` | uncommitted |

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

1. **Finish Phase 0 (E1):**
   - Lock file and dev requirements.
   - Rewrite the unpushed commit without attribution. Ask first.
2. **Phase 1 (E3–E6):** the package, tests, pinned parameters and `summary.json`. Numbers must
   not move.
3. **Phase 2 (E7–E11):** delayed entry, one value definition, survival risk for targeting, AFT,
   ratio sensitivity.
4. **Phase 3 (E12–E14):** churn reasons and CLTV, the SQL layer, the experiment notebook.
5. **Phase 4 (E15–E17):** dashboard, `build_docs.py`, README and FINDINGS rewrite.
6. **Phase 5 (E18–E19):** CI, then publish (licence check, secret scan, owner's approval).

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

**Python 3.11 is not installed on the owner's Mac.** The venv uses 3.12, while the README says
3.11+.

---

## 7 · Where things live

| What | Where |
|---|---|
| Notebooks | repo root (move to `notebooks/` in E3) |
| Shared code | `churn_utils.py` (becomes the `churn/` package in E3) |
| Plots | `plots/` (tracked) |
| Raw and processed data | `data/` (gitignored, regenerated) |
| IBM extended data | kagglehub cache: `ylchang/telco-customer-churn-1113` (5 files) and `yeanzc/telco-customer-churn-ibm-dataset` |
| Roadmap | `docs/future_enhancements.md` |
| Original kickoff prompt | `_private/kickoff-customer-churn-prediction.md` (gitignored) |
| Interview prep | `~/Documents/Claude/Career Development/Portfolio Reference/ChurnPrediction_InterviewPrep.md` |
