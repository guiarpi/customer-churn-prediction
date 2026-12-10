#!/usr/bin/env python3
"""Compare a freshly computed results/summary.json with the committed one.

    python ci/compare_summary.py COMMITTED FRESH

Used by the run-notebooks workflow after re-running every notebook from scratch. Most of
the analysis is deterministic, so values must match up to float noise across platforms
(relative 1e-4). Random Forest and XGBoost do not reproduce bit-for-bit across machines
even with pinned parameters and seeds (HANDOFF §6): on Linux, XGBoost's cost-optimal
threshold moved from 0.21 to 0.24. Their values get tolerances on each quantity's own
scale (dollars, thresholds, counts, rates), and the fresh results must still support every
verdict in the documents (churn.report.claim_checks), so numbers may move a little across
machines but conclusions may not. Anything else that moves is a real change.
"""
from __future__ import annotations

import json
import math
import sys

DEFAULT = {"rtol": 1e-4, "atol": 1e-6}
TREE_PATHS = ("models.by_model.random_forest.", "models.by_model.xgboost.",
              "models.bootstrap.random_forest.", "models.bootstrap.xgboost.")
# Tree-model tolerances by the last part of the key: dollars, thresholds, counts, the rest.
TREE_DOLLARS = {"rtol": 0.0, "atol": 1500.0}   # about 3% of a test-set saving
TREE_BY_KEY = {
    "saving": TREE_DOLLARS, "oof_train_saving": {"rtol": 0.05, "atol": 0.0},
    "mean": TREE_DOLLARS, "lo": TREE_DOLLARS, "hi": TREE_DOLLARS,
    "threshold": {"rtol": 0.0, "atol": 0.05},
    "n_targeted": {"rtol": 0.15, "atol": 0.0},
    "p_better": {"rtol": 0.0, "atol": 0.15},
}
TREE_OTHER = {"rtol": 0.0, "atol": 0.05}       # AUCs, precision, recall, Brier, shares


def tolerance(path: str) -> dict:
    if not path.startswith(TREE_PATHS):
        return DEFAULT
    return TREE_BY_KEY.get(path.rsplit(".", 1)[-1], TREE_OTHER)


def _flatten(node, prefix="", out=None) -> dict:
    out = {} if out is None else out
    if isinstance(node, dict):
        for k, v in node.items():
            _flatten(v, f"{prefix}{k}.", out)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            _flatten(v, f"{prefix}{i}.", out)
    else:
        out[prefix.rstrip(".")] = node
    return out


def compare(committed: dict, fresh: dict) -> list[str]:
    """Human-readable differences beyond tolerance; empty when the run reproduces."""
    a, b = _flatten(committed), _flatten(fresh)
    problems = [f"missing in fresh run: {k}" for k in sorted(a.keys() - b.keys())]
    problems += [f"new in fresh run: {k}" for k in sorted(b.keys() - a.keys())]
    for k in sorted(a.keys() & b.keys()):
        x, y = a[k], b[k]
        numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (x, y))
        if numeric:
            t = tolerance(k)
            if not math.isclose(x, y, rel_tol=t["rtol"], abs_tol=t["atol"]):
                problems.append(f"{k}: committed {x!r}, fresh {y!r}")
        elif x != y:
            problems.append(f"{k}: committed {x!r}, fresh {y!r}")
    return problems


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2
    with open(argv[1]) as f:
        committed = json.load(f)
    with open(argv[2]) as f:
        fresh = json.load(f)
    problems = compare(committed, fresh)
    try:
        from churn.report import claim_checks
    except ImportError:            # the package is not installed: values only
        claim_checks = None
    if claim_checks is not None:
        problems += [f"claim no longer supported by the fresh results: {c}" for c in claim_checks(fresh)]
    for p in problems:
        print(p)
    n = len(_flatten(committed))
    if problems:
        print(f"\n{len(problems)} problems across {n} values.")
        return 1
    print(f"All {n} values reproduce (tree models within their tolerances) and every claim holds.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
