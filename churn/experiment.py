"""Design and checks for a randomised save-rate experiment (notebook 07).

The save rate (share of would-be churners an offer keeps) is the assumption every money
figure leans on, and observational data cannot measure it (notebook 06, Step 5). A holdout
test can: offer to a random treatment group of the call list, withhold from a control
group, compare churn over a readout window. If the window churn probability is p and the
offer saves a share s of would-be churners, treated churn is p x (1 - s).

Normal-approximation formulas for two independent proportions (no continuity correction).
"""
from __future__ import annotations

import hashlib

import numpy as np
from scipy.stats import chisquare, norm


def _z_alpha(alpha: float, two_sided: bool) -> float:
    return norm.ppf(1 - alpha / 2) if two_sided else norm.ppf(1 - alpha)


def power(p_control: float, p_treat: float, n_control: int, n_treat: int,
          alpha: float = 0.05, two_sided: bool = False) -> float:
    """Power to detect p_treat < p_control (or a difference, if two-sided)."""
    pbar = (n_control * p_control + n_treat * p_treat) / (n_control + n_treat)
    se0 = np.sqrt(pbar * (1 - pbar) * (1 / n_control + 1 / n_treat))
    se1 = np.sqrt(p_control * (1 - p_control) / n_control + p_treat * (1 - p_treat) / n_treat)
    return float(norm.cdf((abs(p_control - p_treat) - _z_alpha(alpha, two_sided) * se0) / se1))


def sample_size(p_control: float, p_treat: float, alpha: float = 0.05, power_target: float = 0.8,
                treat_ratio: float = 1.0, two_sided: bool = False) -> tuple[int, int]:
    """(n_control, n_treat) with n_treat = treat_ratio x n_control."""
    if p_control == p_treat:
        raise ValueError("p_control and p_treat must differ")
    k = treat_ratio
    pbar = (p_control + k * p_treat) / (1 + k)
    za, zb = _z_alpha(alpha, two_sided), norm.ppf(power_target)
    n_c = (za * np.sqrt(pbar * (1 - pbar) * (1 + 1 / k))
           + zb * np.sqrt(p_control * (1 - p_control) + p_treat * (1 - p_treat) / k)) ** 2 \
        / (p_control - p_treat) ** 2
    n_c = int(np.ceil(n_c))
    return n_c, int(np.ceil(k * n_c))


def min_detectable_save_rate(p_window: float, n_control: int, n_treat: int, alpha: float = 0.05,
                             power_target: float = 0.8, two_sided: bool = False) -> float:
    """Smallest save rate s detectable with the given power: treated churn = p_window x (1 - s).
    Returns NaN if even s = 1 (no treated churn) is not detectable."""
    def pw(s):
        return power(p_window, p_window * (1 - s), n_control, n_treat, alpha, two_sided)

    if pw(1.0) < power_target:
        return float("nan")
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if pw(mid) >= power_target else (mid, hi)
    return hi


def assign(ids, salt: str, treat_share: float = 0.5) -> np.ndarray:
    """Deterministic assignment by salted hash: the same id and salt always land in the same
    arm, independent of row order, so the split can be re-derived and audited later."""
    u = np.array([int(hashlib.sha256(f"{salt}:{i}".encode()).hexdigest()[:15], 16) / 16 ** 15
                  for i in ids])
    return np.where(u < treat_share, "treatment", "control")


def srm_pvalue(n_treat: int, n_control: int, treat_share: float = 0.5) -> float:
    """Sample-ratio-mismatch check: chi-square p-value of the observed split against the design.
    A very small p (the usual alarm is < 0.001) means the assignment or logging is broken."""
    total = n_treat + n_control
    return float(chisquare([n_treat, n_control], [total * treat_share, total * (1 - treat_share)]).pvalue)


def analyse(churned_treat: int, n_treat: int, churned_control: int, n_control: int,
            alpha: float = 0.05) -> dict:
    """Read out the holdout test.

    save_rate = 1 - relative risk of churn (treatment / control), with a two-sided
    (1 - 2 alpha) confidence interval from the log relative risk, and the one-sided z-test
    p-value for 'treated churn is lower'. The decision rule in notebook 07 uses all three."""
    pt, pc = churned_treat / n_treat, churned_control / n_control
    pbar = (churned_treat + churned_control) / (n_treat + n_control)
    z = (pc - pt) / np.sqrt(pbar * (1 - pbar) * (1 / n_treat + 1 / n_control))
    rr = pt / pc
    se = np.sqrt((1 - pt) / churned_treat + (1 - pc) / churned_control)
    zc = norm.ppf(1 - alpha)
    return {"churn_treat": pt, "churn_control": pc, "save_rate": 1 - rr,
            "ci_low": 1 - rr * np.exp(zc * se), "ci_high": 1 - rr * np.exp(-zc * se),
            "p_value": float(norm.sf(z))}
