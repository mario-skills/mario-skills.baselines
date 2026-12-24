"""The plumbing, on the made-up game with stub models."""

import numpy as np
import pandas as pd

from analysis import prompts
from analysis.env import ToyClips
from analysis.loop import Settings, play
from analysis.system1 import StubSystem1
from analysis.system2 import StubSystem2
from analysis.trigger import ConfidenceTrigger, confidence, entropy


def run(tmp_path, name, with_system2):
    settings = Settings(name, 2, 1, 2, 1)
    paths = [tmp_path / f"{name}_{kind}.csv" for kind in ("decisions", "hints", "clips")]
    play(ToyClips(n_clips=2), StubSystem1(seed=0), StubSystem2() if with_system2 else None,
         ConfidenceTrigger(0.6, 5) if with_system2 else None, settings, *paths)
    return [pd.read_csv(path) for path in paths]


def test_probabilities_sum_to_one(tmp_path):
    decisions, _, clips = run(tmp_path, "s1", with_system2=False)
    columns = [f"p_{key}" for key in prompts.ACTION_KEYS]
    assert np.allclose(decisions[columns].sum(axis=1), 1.0)
    assert len(decisions) == clips["decisions"].sum()
    assert set(clips["outcome"]) <= {"completed", "died", "timeout"}


def test_same_seed_same_tables(tmp_path):
    first = run(tmp_path / "a", "s1", with_system2=False)
    second = run(tmp_path / "b", "s1", with_system2=False)
    for one, two in zip(first, second):
        pd.testing.assert_frame_equal(one, two)


def test_hints_reach_system1(tmp_path):
    decisions, hints, clips = run(tmp_path, "s1s2", with_system2=True)
    assert len(hints) == clips["s2_calls"].sum() > 0
    triggered = decisions[decisions["triggered"]]
    assert len(triggered) == len(hints)
    assert (triggered["confidence_before_hint"] < 0.6).all()
    assert (triggered["hint_id"] > 0).all()


def test_trigger_refractory():
    trigger = ConfidenceTrigger(threshold=0.5, refractory=3)
    fired = [trigger.fire(0.2, step) for step in range(8)]
    assert fired == [True, False, False, False, True, False, False, False]
    assert not trigger.fire(0.9, 20)


def test_confidence_and_entropy():
    uniform = np.full(9, 1 / 9)
    assert np.isclose(confidence(uniform), 1 / 9)
    assert np.isclose(entropy(uniform), np.log(9))
    assert entropy(np.eye(9)[0]) == 0.0
