"""results/summary.json: the single source of every number quoted in README, FINDINGS,
the dashboard and the interview-prep file.

Each notebook calls `record(section, {...})` with its headline numbers. Floats are rounded
so the file is stable across machines and diffs stay readable.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from churn import config

FLOAT_DIGITS = 6


def _clean(value):
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        v = float(value)
        if math.isnan(v) or math.isinf(v):
            return None
        return round(v, FLOAT_DIGITS)
    return value


def load(path: Path = config.SUMMARY_FILE) -> dict:
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else {}


def record(section: str, values: dict, path: Path = config.SUMMARY_FILE) -> dict:
    """Replace one section of the summary (other sections are kept) and write it back."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    summary = load(path)
    summary[section] = _clean(values)
    path.write_text(json.dumps(dict(sorted(summary.items())), indent=2, sort_keys=False) + "\n")
    return summary[section]


def get(key: str, summary: dict | None = None):
    """Dotted lookup, e.g. get('logistic.test_saving')."""
    node = load() if summary is None else summary
    for part in key.split("."):
        node = node[part]
    return node
