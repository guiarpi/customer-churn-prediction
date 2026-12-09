"""Shared plot style."""
from __future__ import annotations

from churn import config


def setup_plots():
    import matplotlib.pyplot as plt
    import seaborn as sns

    config.PLOTS_DIR.mkdir(exist_ok=True)
    sns.set_style("whitegrid")
    plt.rcParams["figure.figsize"] = (11, 6)
    plt.rcParams["font.size"] = 11
    plt.rcParams["axes.titleweight"] = "bold"


def save(fig_name: str, dpi: int = 130):
    """Save the current figure to plots/<fig_name>.png."""
    import matplotlib.pyplot as plt

    plt.savefig(config.PLOTS_DIR / f"{fig_name}.png", dpi=dpi, bbox_inches="tight")
