"""Does the confidence of System 1 drop before a clip ends badly?

Reads the decision log of the System 1 baseline and writes two small tables.
"""

import numpy as np
import pandas as pd

# Windows of decisions before the end of the clip (about 15 decisions per second).
WINDOWS = [(0, 4), (5, 14), (15, 29), (30, None)]
QUANTILES = [0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]


def _window_label(low, high):
    return f"{low}+" if high is None else f"{low}-{high}"


def confidence_by_outcome(decisions):
    """Mean and median confidence by clip outcome and by distance to the end of the clip."""
    rows = []
    for outcome, by_outcome in decisions.groupby("outcome"):
        for low, high in WINDOWS:
            to_end = by_outcome["decisions_to_end"]
            inside = by_outcome[(to_end >= low) & (to_end <= (np.inf if high is None else high))]
            if len(inside):
                rows.append({
                    "outcome": outcome, "decisions_to_end": _window_label(low, high),
                    "n_decisions": len(inside), "n_clips": inside["clip_code"].nunique(),
                    "mean_confidence": inside["confidence"].mean(),
                    "median_confidence": inside["confidence"].median(),
                    "mean_entropy": inside["entropy"].mean(),
                })
    return pd.DataFrame(rows)


def confidence_quantiles(decisions):
    """Quantiles of the confidence over all decisions: where a threshold can be put."""
    values = decisions["confidence"].quantile(QUANTILES)
    return pd.DataFrame({"quantile": QUANTILES, "confidence": values.to_numpy()})


def threshold_at(quantiles_path, quantile):
    """The confidence at `quantile`, read from the table written by `write_tables`."""
    table = pd.read_csv(quantiles_path)
    match = table[np.isclose(table["quantile"], quantile)]
    if match.empty:
        raise ValueError(f"quantile {quantile} is not in {quantiles_path}: "
                         f"choose one of {QUANTILES}")
    return float(match["confidence"].iloc[0])


def write_tables(decisions_path, by_outcome_path, quantiles_path):
    decisions = pd.read_csv(decisions_path)
    confidence_by_outcome(decisions).to_csv(by_outcome_path, index=False)
    confidence_quantiles(decisions).to_csv(quantiles_path, index=False)
