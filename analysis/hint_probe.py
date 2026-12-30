"""Does System 1 follow a hint in words?

Sends moments of the clips it played, as it saw them in the game, first without a hint and
then with each hint of `HINT_PROBE_HINTS` (analysis/prompts.py), and measures how the
probability of the action that the hint asks for moves.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from analysis import frames, prompts


def _row(name, hint, target, without, with_hint):
    p, q = without.probabilities, with_hint.probabilities
    index = None if target is None else prompts.ACTION_KEYS.index(target)
    return {
        "frame": name, "hint": hint, "target": target or "",
        "p_target_without": np.nan if index is None else float(p[index]),
        "p_target_with": np.nan if index is None else float(q[index]),
        "action_without": prompts.ACTION_KEYS[int(np.argmax(p))],
        "action_with": prompts.ACTION_KEYS[int(np.argmax(q))],
        "total_variation": float(0.5 * np.abs(q - p).sum()),
        "input_tokens_without": without.input_tokens, "input_tokens_with": with_hint.input_tokens,
        "latency_s_without": without.latency_s, "latency_s_with": with_hint.latency_s,
    }


def probe(system1, histories, downscale):
    """One row per moment and hint. The call without a hint is made once per moment."""
    rows = []
    for name, history in histories:
        sent = frames.encode(history, downscale)
        without = system1.decide(sent)
        for hint, target in prompts.HINT_PROBE_HINTS.items():
            rows.append(_row(name, hint, target, without, system1.decide(sent, hint)))
    return pd.DataFrame(rows)


def summarise(table):
    """One row per hint, in the order of the prompts. No target: only what moved at all."""
    rows = []
    for hint, target in prompts.HINT_PROBE_HINTS.items():
        t = table[table["hint"] == hint]
        directed = target is not None
        rows.append({
            "hint": hint, "target": target or "", "frames": len(t),
            "mean_p_target_without": t["p_target_without"].mean(),
            "mean_p_target_with": t["p_target_with"].mean(),
            "share_target_rises": (t["p_target_with"] > t["p_target_without"]).mean()
            if directed else np.nan,
            "share_target_wins_without": (t["action_without"] == target).mean()
            if directed else np.nan,
            "share_target_wins_with": (t["action_with"] == target).mean()
            if directed else np.nan,
            "share_action_changes": (t["action_without"] != t["action_with"]).mean(),
            "mean_total_variation": t["total_variation"].mean(),
        })
    return pd.DataFrame(rows)


def write_tables(table, table_path, summary_path):
    Path(table_path).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(table_path, index=False)
    summary = summarise(table)
    summary.to_csv(summary_path, index=False)
    return summary
