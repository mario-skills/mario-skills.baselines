"""The plumbing, on the made-up game with stub models."""

import numpy as np
import pandas as pd
import pytest

from analysis import prompts, usage
from analysis.env import ToyClips
from analysis.loop import ADDED_COLUMNS, Settings, play
from analysis.system1 import StubSystem1
from analysis.system2 import StubSystem2
from analysis.trigger import ConfidenceTrigger, confidence, entropy


def run(tmp_path, name, with_system2):
    settings = Settings(name, 2, 1, 2, 1)
    paths = [tmp_path / f"{name}_{kind}.csv" for kind in ("decisions", "hints", "clips")]
    play(ToyClips(n_clips=2), StubSystem1(seed=0), StubSystem2() if with_system2 else None,
         ConfidenceTrigger(0.6, 5) if with_system2 else None, settings, *paths)
    return [pd.read_csv(path) for path in paths]


def assert_same_tables(first, second):
    """Equal, except for what is measured on the machine: it is never twice the same."""
    for one, two in zip(first, second):
        pd.testing.assert_frame_equal(one.drop(columns=usage.COLUMNS, errors="ignore"),
                                      two.drop(columns=usage.COLUMNS, errors="ignore"))


def test_probabilities_sum_to_one(tmp_path):
    decisions, _, clips = run(tmp_path, "s1", with_system2=False)
    columns = [f"p_{key}" for key in prompts.ACTION_KEYS]
    assert np.allclose(decisions[columns].sum(axis=1), 1.0)
    assert len(decisions) == clips["decisions"].sum()
    assert set(clips["outcome"]) <= {"completed", "died", "timeout"}


def test_same_seed_same_tables(tmp_path):
    first = run(tmp_path / "a", "s1", with_system2=False)
    second = run(tmp_path / "b", "s1", with_system2=False)
    assert_same_tables(first, second)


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


class Interrupted(Exception):
    pass


class StoppingClips(ToyClips):
    """The made-up game, stopped once: at the reset of a clip, or at a step inside it."""

    def __init__(self, stop_clip, stop_step=None, **kwargs):
        super().__init__(**kwargs)
        self._stop_clip, self._stop_step, self._steps = stop_clip, stop_step, 0

    def reset(self, clip):
        self._steps = 0
        if clip.clip_code == self._stop_clip and self._stop_step is None:
            self._stop_clip = None
            raise Interrupted
        return super().reset(clip)

    def step(self, action):
        self._steps += 1
        if self._clip.clip_code == self._stop_clip and self._steps == self._stop_step:
            self._stop_clip = None
            raise Interrupted
        return super().step(action)


def play_stopped_once(tmp_path, env):
    """Play s1s2 on `env`, which stops once, then run the same call again."""
    settings = Settings("s1s2", 2, 1, 2, 1)
    paths = [tmp_path / f"s1s2_{kind}.csv" for kind in ("decisions", "hints", "clips")]
    system1, system2, trigger = StubSystem1(seed=0), StubSystem2(), ConfidenceTrigger(0.6, 5)
    try:
        play(env, system1, system2, trigger, settings, *paths)
    except Interrupted:
        assert not paths[2].is_file()  # the clip table marks a finished run
        play(env, system1, system2, trigger, settings, *paths)
    return [pd.read_csv(path) for path in paths]


def test_resume_between_clips_gives_the_same_tables(tmp_path):
    whole = run(tmp_path / "whole", "s1s2", with_system2=True)
    resumed = play_stopped_once(tmp_path / "resumed", StoppingClips("toy001", n_clips=2))
    assert_same_tables(whole, resumed)


def test_resume_inside_a_clip_plays_it_once(tmp_path):
    decisions, hints, clips = play_stopped_once(
        tmp_path, StoppingClips("toy001", stop_step=3, n_clips=3))
    assert list(clips["clip_code"]) == ["toy000", "toy001", "toy002"]
    assert len(decisions) == clips["decisions"].sum()
    assert len(hints) == clips["s2_calls"].sum()
    assert not decisions.duplicated(["clip_code", "step"]).any()


def test_a_line_cut_short_is_played_again(tmp_path):
    whole = run(tmp_path, "s1", with_system2=False)
    progress = tmp_path / "s1_clips_progress.csv"
    lines = progress.read_text().splitlines()
    progress.write_text("\n".join(lines[:-1] + [lines[-1][:20]]))  # no newline, cut short
    (tmp_path / "s1_clips.csv").unlink()
    again = run(tmp_path, "s1", with_system2=False)
    assert list(again[2]["clip_code"]) == list(whole[2]["clip_code"])
    assert len(again[0]) == again[2]["decisions"].sum()


def test_each_clip_has_its_time_cpu_and_memory(tmp_path):
    _, _, clips = run(tmp_path, "s1", with_system2=False)
    assert (clips[usage.COLUMNS] > 0).all().all()
    assert clips.columns[-1] == "s2_waited_s"  # what `_finished_clips` relies on


@pytest.mark.parametrize("lacking", [ADDED_COLUMNS, ADDED_COLUMNS[:3]])
def test_an_older_progress_file_is_resumed(tmp_path, lacking):
    whole = run(tmp_path, "s1", with_system2=False)
    progress = tmp_path / "s1_clips_progress.csv"
    older = pd.read_csv(progress, dtype=str).drop(columns=lacking).iloc[:1]
    older.to_csv(progress, index=False)
    first_clip = progress.read_text().splitlines()[1]
    (tmp_path / "s1_clips.csv").unlink()

    decisions, _, clips = run(tmp_path, "s1", with_system2=False)
    assert list(clips.columns) == list(whole[2].columns)
    assert list(clips["clip_code"]) == ["toy000", "toy001"]
    assert clips[lacking].isna().all(axis=1).tolist() == [True, False]
    assert clips["human_frames"].iloc[1] == 160
    assert clips["s2_waited_s"].tolist() == [0.0, 0.0]  # nothing shifted
    kept = pd.read_csv(progress, dtype=str, keep_default_na=False).drop(columns=lacking)
    assert ",".join(kept.iloc[0]) == first_clip  # copied as it was, not played again
    assert not decisions.duplicated(["clip_code", "step"]).any()
