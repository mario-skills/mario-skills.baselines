"""What a run cost: calls, tokens, dollars, hours, CPU and memory, by condition and model.

Reads the clip table of each condition (or, while a run is still going, its progress
file) and the prices of invoke.yaml. Nothing is called here.
"""

from pathlib import Path

import numpy as np
import pandas as pd

CONDITIONS = ["s1", "s1s2"]
FREE_MODELS = {"stub"}  # the stub models of a smoke run cost nothing


def dollars(input_tokens, output_tokens, price):
    """Dollars for the tokens, at a price given per million tokens."""
    return (input_tokens * price["input_per_mtok"]
            + output_tokens * price["output_per_mtok"]) / 1e6


def price_of(model, prices):
    if model in FREE_MODELS:
        return {"input_per_mtok": 0.0, "output_per_mtok": 0.0}
    if model not in (prices or {}):
        raise KeyError(f"no price for {model!r}: add it under `prices:` in invoke.yaml, "
                       "with the date it was read and its source.")
    return prices[model]


def _usage(clips, prefix):
    """Hours, CPU and memory of the process that played the clips.

    One process runs both systems: it is counted on the row of System 1 only, so that
    adding the rows does not count it twice. Empty for clips played before it was
    measured; a table that mixes both adds up the measured clips only.
    """
    if prefix != "s1" or "wall_s" not in clips:
        return {"wall_hours": np.nan, "cpu_hours": np.nan, "peak_rss_mb": np.nan}
    return {"wall_hours": clips["wall_s"].sum(min_count=1) / 3600,
            "cpu_hours": clips["cpu_s"].sum(min_count=1) / 3600,
            "peak_rss_mb": clips["peak_rss_mb"].max()}


def _row(clips, finished, prefix, prices):
    """One row of the cost table: System 1 (`s1`) or System 2 (`s2`) of one condition."""
    model = clips[{"s1": "system1", "s2": "system2"}[prefix]].iloc[0]
    input_tokens = int(clips[f"{prefix}_input_tokens"].sum())
    output_tokens = int(clips["s2_output_tokens"].sum()) if prefix == "s2" else 0
    price = price_of(model, prices)
    return {
        "condition": clips["condition"].iloc[0], "subject": clips["subject"].iloc[0],
        "model": model, "finished": finished, "clips": len(clips),
        "decisions": int(clips["decisions"].sum()), "calls": int(clips[f"{prefix}_calls"].sum()),
        "input_tokens": input_tokens, "output_tokens": output_tokens,
        "input_per_mtok": price["input_per_mtok"], "output_per_mtok": price["output_per_mtok"],
        "dollars": dollars(input_tokens, output_tokens, price),
        "latency_hours": clips[f"{prefix}_latency_s"].sum() / 3600,
        "waited_hours": clips[f"{prefix}_waited_s"].sum() / 3600,
        "retries": int(clips[f"{prefix}_retries"].sum()),
        **_usage(clips, prefix),
    }


def cost_table(tables_dir, logs_dirs, prices):
    """One row per condition and model, for the conditions that were played.

    `tables_dir` holds the clip tables of one subject, and `logs_dirs` gives the folder
    of the progress file of each condition.
    """
    rows = []
    for condition in CONDITIONS:
        finished = Path(tables_dir) / f"{condition}_clips.csv"
        progress = Path(logs_dirs[condition]) / f"{condition}_clips_progress.csv"
        path = finished if finished.is_file() else progress
        if not path.is_file():
            continue
        clips = pd.read_csv(path)
        if clips.empty:
            continue
        rows.append(_row(clips, finished.is_file(), "s1", prices))
        if clips["system2"].iloc[0] != "none":
            rows.append(_row(clips, finished.is_file(), "s2", prices))
    return pd.DataFrame(rows)


def write_table(tables_dir, logs_dirs, prices, output_path):
    table = cost_table(tables_dir, logs_dirs, prices)
    if table.empty:
        raise FileNotFoundError(f"no clip table in {tables_dir} and no progress file: "
                                "run `invoke run-s1` first.")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_path, index=False)
    return table
