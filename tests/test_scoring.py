"""Which clips are played and for how long: the rules, on made-up clips and tables."""

from dataclasses import dataclass

import pandas as pd
import pytest

from analysis.env import Clip, ToyClips
from analysis.loop import Settings, play
from analysis.scoring import human_attempts, scene_limits, select, with_limits
from analysis.system1 import StubSystem1


@dataclass
class Spec:
    max_steps: int


def clip(code, scene, frames=100):
    return Clip(code, scene, "sub-xx", "ses-001_run-01", 0, frames, "completed", Spec(frames))


CLIPS = [clip("1", "a"), clip("2", "b"), clip("3", "a", 40), clip("4", "c")]


def test_first_clip_of_each_scene():
    assert [c.clip_code for c in select(CLIPS, "first_per_scene")] == ["1", "2", "4"]
    assert select(CLIPS, "all") == CLIPS
    with pytest.raises(ValueError, match="unknown clip rule"):
        select(CLIPS, "some")


def test_the_limit_reaches_the_game_and_the_human_time_is_kept():
    limited = with_limits(CLIPS[:2], {"a": 300, "b": 50})
    assert [(c.max_frames, c.spec.max_steps, c.human_frames) for c in limited] == [
        (300, 300, 100), (50, 50, 100)]
    assert CLIPS[0].max_frames == CLIPS[0].spec.max_steps == 100  # the original is untouched
    with pytest.raises(KeyError, match="scene c"):
        with_limits(CLIPS, {"a": 300, "b": 50})


def test_limits_ignore_deaths_and_resist_one_odd_attempt():
    frames = [100] * 99 + [5000] + [9000]
    attempts = pd.DataFrame({"scene_id": "a", "frames": frames,
                             "outcome": ["completed"] * 100 + ["death"]})
    (row,) = scene_limits(attempts, 0.95, 2).to_dict("records")
    assert (row["limit_frames"], row["completed_attempts"], row["slowest_frames"]) == (
        200, 100, 5000)


def test_a_scene_never_completed_has_no_limit():
    attempts = pd.DataFrame({"scene_id": ["a", "b"], "frames": [10, 10],
                             "outcome": ["completed", "death"]})
    with pytest.raises(ValueError, match="for: b"):
        scene_limits(attempts, 0.95, 2)


def test_human_attempts_stops_on_a_missing_table(tmp_path):
    folder = tmp_path / "sub-01" / "ses-001" / "func"
    folder.mkdir(parents=True)
    pd.DataFrame({"trial_type": ["gym-retro_game", "scene"], "scene_id": [None, "a"],
                  "clip_code": [None, "001"], "outcome": [None, "completed"],
                  "frame_start": [None, 100], "frame_stop": [None, 160]}).to_csv(
        folder / "x_run-01_desc-scenes_events.tsv", sep="\t", index=False)
    assert human_attempts(tmp_path, "sub-01").to_dict("records") == [
        {"scene_id": "a", "outcome": "completed", "frames": 60}]
    (folder / "x_run-02_desc-scenes_events.tsv").symlink_to(tmp_path / "absent")
    with pytest.raises(FileNotFoundError, match="1 events table"):
        human_attempts(tmp_path, "sub-01")


class LimitedToy(ToyClips):
    """The made-up game, with a longer limit than the human's time."""

    def __init__(self, frames, **kwargs):
        super().__init__(**kwargs)
        self._clips = with_limits(self._clips, {c.scene_id: frames for c in self._clips})


def test_both_scores_come_from_one_attempt(tmp_path):
    tables = {}
    for name, env in (("strict", ToyClips(n_clips=6)), ("long", LimitedToy(2000, n_clips=6))):
        paths = [tmp_path / name / f"{kind}.csv" for kind in ("decisions", "hints", "clips")]
        play(env, StubSystem1(seed=0), None, None, Settings("s1", 2, 1, 2, 1), *paths)
        tables[name] = pd.read_csv(paths[2])
    strict, long = tables["strict"], tables["long"]
    assert (strict["frame_limit"] == 160).all() and (long["frame_limit"] == 2000).all()
    assert (long["human_frames"] == 160).all()
    for table in (strict, long):
        expected = (table["outcome"] == "completed") & (table["frames"] <= 160)
        assert (table["within_human_time"] == expected).all()
