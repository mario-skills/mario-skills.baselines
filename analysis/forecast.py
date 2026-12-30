"""How often would System 2 be called, and what would it cost?

Replays the triggers over the decision log of System 1 alone. It is a forecast: once hints
change the play, the real counts will differ. No model writes anything here: the input
tokens come from the free token-counting endpoint, and the output tokens are an assumption
of invoke.yaml.
"""

import numpy as np
import pandas as pd

from analysis import frames, prompts
from analysis.costs import dollars, price_of
from analysis.trigger import make_triggers


def simulate(decisions, triggers):
    """The calls that `triggers` would have made: one row each, with the name of what fired."""
    calls = []
    for clip_code, clip in decisions.groupby("clip_code", sort=False):
        triggers.reset()
        opened = triggers.opens()
        for row in clip.sort_values("step").itertuples():
            fired = triggers.fire(row.confidence, row.step)
            if opened and row.step == 0:
                fired = "start"
            if fired:
                calls.append({"clip_code": clip_code, "step": row.step, "trigger": fired,
                              "outcome": row.outcome})
            triggers.observe(row.x_pos)
    return pd.DataFrame(calls, columns=["clip_code", "step", "trigger", "outcome"])


def scenarios(threshold, refractory, stuck, start=False):
    """Each trigger alone, then what the run will use."""
    alone = {"confidence": make_triggers(threshold, refractory)}
    if stuck:
        alone["stuck"] = make_triggers(None, refractory, stuck)
        alone["confidence+stuck"] = make_triggers(threshold, refractory, stuck)
    if start:
        alone[f"start+{list(alone)[-1]}"] = make_triggers(threshold, refractory, stuck, start)
    return alone


def input_tokens_per_call(system2, calls, decisions, histories_of, downscale, max_requests):
    """Mean input tokens of the real request, at a few of the forecast calls."""
    if calls.empty:
        return np.nan
    chosen = np.linspace(0, len(calls) - 1, min(max_requests, len(calls)), dtype=int)
    picked = calls.iloc[np.unique(chosen)]
    log = decisions.set_index(["clip_code", "step"])
    columns = [f"p_{key}" for key in prompts.ACTION_KEYS]
    places = list(zip(picked["clip_code"], picked["step"]))
    counts = [
        system2.count_input_tokens(frames.encode(history, downscale),
                                   log.loc[place, columns].to_numpy(dtype=float),
                                   stuck=fired in ("stuck", "both"),
                                   start=fired == "start")
        for place, fired, (_, history) in zip(places, picked["trigger"], histories_of(places))]
    return float(np.mean(counts))


def _row(name, outcome, decisions, calls):
    n_decisions = len(decisions)
    return {"triggers": name, "outcome": outcome, "clips": decisions["clip_code"].nunique(),
            "decisions": n_decisions, "calls": len(calls),
            "start_calls": int((calls["trigger"] == "start").sum()),
            "clips_with_call": calls["clip_code"].nunique(),
            "calls_per_decision": len(calls) / n_decisions}


def forecast_table(decisions, simulated, system1, system2, tokens, prices):
    """One row per trigger and clip outcome, and a total, each with its dollars.

    `tokens` holds the tokens of one call: `s2_input`, `s2_output`, `s1_input`. The dollars
    are those that the hints add: each call to System 2, and the second decision of
    System 1, which a call at the start does not need. The first decisions, paid with or
    without hints, are not in it.
    """
    rows = []
    for name, calls in simulated.items():
        for outcome, clips in decisions.groupby("outcome"):
            rows.append(_row(name, outcome, clips, calls[calls["outcome"] == outcome]))
        rows.append(_row(name, "all", decisions, calls))
    table = pd.DataFrame(rows)
    table["system2"] = system2
    table["s2_input_tokens_per_call"] = tokens["s2_input"]
    table["s2_output_tokens_per_call_assumed"] = tokens["s2_output"]
    table["s1_input_tokens_per_call"] = tokens["s1_input"]
    table["s2_dollars"] = table["calls"] * dollars(tokens["s2_input"], tokens["s2_output"],
                                                   price_of(system2, prices))
    table["s1_dollars"] = (table["calls"] - table["start_calls"]) * dollars(
        tokens["s1_input"], 0, price_of(system1, prices))
    table["dollars"] = table["s2_dollars"] + table["s1_dollars"]
    return table
