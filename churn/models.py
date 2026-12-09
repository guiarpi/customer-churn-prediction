"""Model factories, and the pinned hyperparameters from the Optuna searches in notebook 03.

Optuna's TPE sampler is seeded, but tiny floating-point differences between machines change
its search path, so a re-run elsewhere finds different "best" parameters (observed 9 Dec 2026:
Random Forest saving $15.7k -> $15.2k). The results are therefore pinned in
params/tuned_params.json and loaded by default; notebook 03 re-runs the search only when
RETUNE = True, and then overwrites the file.
"""
from __future__ import annotations

import json
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from churn import config

# Selected in notebook 02: the most regularised model within 0.001 CV log loss of the best.
LR_C = 0.1
LR_L1_RATIO = 1.0


def make_lr(C: float = LR_C, l1_ratio: float = LR_L1_RATIO):
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=C, l1_ratio=l1_ratio, solver="saga", max_iter=5000,
                                            random_state=config.RANDOM_STATE))


def make_rf(params: dict):
    return RandomForestClassifier(**params, class_weight="balanced_subsample",
                                  random_state=config.RANDOM_STATE, n_jobs=-1)


def make_xgb(params: dict, scale_pos_weight: float):
    from xgboost import XGBClassifier

    return XGBClassifier(**params, scale_pos_weight=scale_pos_weight, eval_metric="logloss",
                         random_state=config.RANDOM_STATE, n_jobs=-1)


def load_tuned_params(path: Path = config.TUNED_PARAMS_FILE) -> dict:
    return json.loads(Path(path).read_text())


def save_tuned_params(params: dict, path: Path = config.TUNED_PARAMS_FILE, note: str = "") -> None:
    payload = {"_note": note, **params} if note else params
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2) + "\n")
