"""Which clips are played and for how long: the rules, on made-up clips.

How a limit is computed is tested in MariHA (`mariha/eval/tests/test_limits.py`).
"""

from dataclasses import dataclass, replace
from pathlib import Path

import pandas as pd
import pytest

from analysis.env import Clip, ToyClips, limited, use_mariha
from analysis.loop import Settings, play
from analysis.scoring import select
from analysis.system1 import StubSystem1

MARIHA = Path(__file__).parents[1] / "source_data" / "mariha"


@dataclass
class Spec:
    scene_id: str
    max_steps: int


def clip(code, scene, frames=100):
    return Clip(code, scene, "sub-xx", "ses-001_run-01", 0, frames, "completed",
                Spec(scene, frames))


CLIPS = [clip("1", "a"), clip("2", "b"), clip("3", "a", 40), clip("4", "c")]


def test_first_clip_of_each_scene():
    assert [c.clip_code for c in select(CLIPS, "first_per_scene")] == ["1", "2", "4"]
    assert select(CLIPS, "all") == CLIPS
    with pytest.raises(ValueError, match="unknown clip rule"):
        select(CLIPS, "some")


@pytest.mark.skipif(not (MARIHA / "mariha").exists(), reason="MariHA is not fetched")
def test_clips_spread_over_each_scene(monkeypatch):
    monkeypatch.setenv("MARIHA_DATA_ROOT", "")  # restored after the test
    use_mariha(MARIHA, MARIHA.parent / "mario_data")
    many = [clip(str(n), "ab"[n % 2]) for n in range(12)] + [clip("99", "c")]
    chosen = select(many, "spread_per_scene", 3)
    assert [c.clip_code for c in chosen] == ["2", "3", "6", "7", "10", "11", "99"]
    with pytest.raises(ValueError, match="clips_per_scene"):
        select(many, "spread_per_scene")


@pytest.mark.skipif(not (MARIHA / "mariha").exists(), reason="MariHA is not fetched")
def test_the_limit_reaches_the_game_and_the_human_time_is_kept(monkeypatch):
    monkeypatch.setenv("MARIHA_DATA_ROOT", "")  # restored after the test
    use_mariha(MARIHA, MARIHA.parent / "mario_data")
    changed = limited(CLIPS[:2], {"a": 300, "b": 50})
    assert [(c.max_frames, c.spec.max_steps, c.human_frames) for c in changed] == [
        (300, 300, 100), (50, 50, 100)]
    assert CLIPS[0].max_frames == CLIPS[0].spec.max_steps == 100  # the original is untouched
    with pytest.raises(KeyError, match="scene c"):
        limited(CLIPS, {"a": 300, "b": 50})


class LimitedToy(ToyClips):
    """The made-up game, with a longer limit than the human's time."""

    def __init__(self, frames, **kwargs):
        super().__init__(**kwargs)
        self._clips = [replace(c, max_frames=frames) for c in self._clips]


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
