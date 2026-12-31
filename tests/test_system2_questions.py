"""The forecast, the hint probe and the words sent to System 2."""

import numpy as np
import pandas as pd
import pytest

from analysis import hint_probe, prompts
from analysis.forecast import forecast_table, scenarios, simulate
from analysis.frame_probe import histories_at
from analysis.system1 import Decision

STUCK = {"window": 3, "min_pixels": 8}


def log(clip_code, outcome, confidences, positions):
    return pd.DataFrame({"clip_code": clip_code, "step": range(len(positions)),
                         "confidence": confidences, "x_pos": positions, "outcome": outcome})


def test_forecast_counts_and_dollars():
    decisions = pd.concat([log("a", "completed", [0.1] + [0.9] * 9, range(0, 100, 10)),
                           log("b", "timeout", [0.9] * 10, [50] * 10)])
    simulated = {name: simulate(decisions, triggers)
                 for name, triggers in scenarios(0.5, 4, STUCK).items()}
    prices = {"fast": {"input_per_mtok": 1.0, "output_per_mtok": 0.0},
              "slow": {"input_per_mtok": 2.0, "output_per_mtok": 10.0}}
    tokens = {"s2_input": 1000, "s2_output": 100, "s1_input": 500}
    table = forecast_table(decisions, simulated, "fast", "slow", tokens, prices)
    calls = table.set_index(["triggers", "outcome"])["calls"]
    assert calls["confidence", "all"] == calls["confidence", "completed"] == 1
    assert calls["stuck", "all"] == calls["stuck", "timeout"] == 2  # steps 3 and 8
    assert calls["confidence+stuck", "all"] == 3
    total = table.set_index(["triggers", "outcome"]).loc[("confidence+stuck", "all")]
    assert total["calls_per_decision"] == pytest.approx(3 / 20)
    assert total["dollars"] == pytest.approx(3 * (0.002 + 0.001 + 0.0005))


def test_histories_are_the_frames_the_game_sends():
    def replay(clip_code):
        yield from (np.full((2, 2, 3), step, dtype=np.uint8) for step in range(10))

    found = dict(histories_at([("a", 0), ("a", 5)], replay, 2))
    assert [frame[0, 0, 0] for frame in found["a_00000"]] == [0]
    assert [frame[0, 0, 0] for frame in found["a_00005"]] == [4, 5]
    after_a_wait = dict(histories_at([("a", 0), ("a", 5)], replay, 2, waited=True))
    assert [frame[0, 0, 0] for frame in after_a_wait["a_00000"]] == [0, 1]
    assert [frame[0, 0, 0] for frame in after_a_wait["a_00005"]] == [5, 6]


class Obedient:
    def decide(self, frames_png, hint=None):
        target = prompts.HINT_PROBE_HINTS.get(hint) or "right"
        return Decision(np.eye(9)[prompts.ACTION_KEYS.index(target)], 0.0, 10)


def test_hint_probe_of_a_player_that_obeys():
    table = hint_probe.probe(Obedient(), [("a", [np.zeros((4, 4, 3), dtype=np.uint8)])], 1)
    summary = hint_probe.summarise(table).set_index("target")
    assert len(table) == len(prompts.HINT_PROBE_HINTS)
    assert (summary.loc[["jump", "left_run"], "mean_p_target_with"] == 1).all()
    assert summary.loc["", "mean_total_variation"] == 0
    assert np.isnan(summary.loc["", "mean_p_target_with"])


def test_words_of_system2():
    for text in prompts.ACTION_CRITERIA.values():
        assert text in prompts.SYSTEM2_SYSTEM
    p = np.full(9, 1 / 9)
    assert prompts.SYSTEM2_STUCK not in prompts.system2_user_text(p)
    assert prompts.system2_user_text(p, stuck=True).endswith(prompts.SYSTEM2_STUCK)
    assert prompts.system2_user_text(None, start=True) == prompts.SYSTEM2_START
    assert prompts.SYSTEM2_START not in prompts.system2_user_text(p, stuck=True)
