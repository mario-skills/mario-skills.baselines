"""Recordings: their names, the resume of a run that records, the events tables and
the check of the replays. On the made-up game, with recordings that are empty files."""

import json

import pandas as pd
import pytest

from analysis.env import ToyClips, recording_name
from analysis.loop import Settings, play
from analysis.recordings import check_replays, events_name, summary_of, write_events
from analysis.system1 import StubSystem1


def test_recording_name_follows_mario_scenes_with_a_run():
    path = recording_name("sub-01", "ses-001_run-02", "w1l1s12", "00102010000122")
    assert path.as_posix() == (
        "sub-01/ses-001/gamelogs/"
        "sub-01_ses-001_task-mario_run-02_level-w1l1_scene-12_clip-00102010000122.bk2")
    assert events_name("sub-01", "ses-001_run-02").as_posix() == (
        "sub-01/ses-001/func/sub-01_ses-001_task-mario_run-02_desc-scenes_events.tsv")


class RecordingToyClips(ToyClips):
    """The made-up game, leaving an empty file where a recording would go."""

    def __init__(self, record_dir, **kwargs):
        super().__init__(**kwargs)
        self._record_dir = record_dir

    def recording(self, clip):
        return self._record_dir / f"{clip.clip_code}.bk2"

    def step(self, action):
        frame, reward, done, info = super().step(action)
        if done:
            self.recording(self._clip).touch()
        return frame, reward, done, info


def play_recorded(tmp_path, n_clips=3):
    paths = [tmp_path / f"s1_{kind}.csv" for kind in ("decisions", "hints", "clips")]
    play(RecordingToyClips(tmp_path, n_clips=n_clips), StubSystem1(seed=0), None, None,
         Settings("s1", 2, 1, 2, 1), *paths)
    return [pd.read_csv(path) for path in paths]


def test_a_clip_without_its_recording_is_played_again(tmp_path):
    whole = play_recorded(tmp_path)
    assert all((tmp_path / f"toy00{index}.bk2").is_file() for index in range(3))
    (tmp_path / "toy001.bk2").unlink()
    (tmp_path / "s1_clips.csv").unlink()
    again = play_recorded(tmp_path)
    assert (tmp_path / "toy001.bk2").is_file()
    # The stub of System 1 went on from its seed, so only the shape is compared.
    assert sorted(again[2]["clip_code"]) == sorted(whole[2]["clip_code"])
    assert not again[0].duplicated(["clip_code", "step"]).any()
    assert len(again[0]) == again[2]["decisions"].sum()


def test_a_recording_that_is_a_link_counts_even_when_broken(tmp_path):
    whole = play_recorded(tmp_path)
    (tmp_path / "toy001.bk2").unlink()
    (tmp_path / "toy001.bk2").symlink_to(tmp_path / "annex" / "not-on-this-machine")
    (tmp_path / "s1_clips.csv").unlink()
    again = play_recorded(tmp_path)
    for one, two in zip(whole, again):
        pd.testing.assert_frame_equal(one, two)


def annex(tmp_path, path):
    """Turn a file into what `datalad save` makes of it: a link to a read-only file."""
    target = tmp_path / "annex" / path.name
    target.parent.mkdir(exist_ok=True)
    path.rename(target)
    target.chmod(0o444)
    path.symlink_to(target)
    return target


def test_a_run_resumes_from_logs_saved_in_the_annex(tmp_path):
    play_recorded(tmp_path, n_clips=2)
    logs = [tmp_path / f"s1_{kind}.csv" for kind in ("decisions", "hints", "clips_progress")]
    saved = [annex(tmp_path, path) for path in logs]
    before = [target.read_bytes() for target in saved]
    (tmp_path / "s1_clips.csv").unlink()
    decisions, _, clips = play_recorded(tmp_path, n_clips=3)
    assert len(clips) == 3 and len(decisions) == clips["decisions"].sum()
    assert not any(path.is_symlink() for path in logs)
    assert before == [target.read_bytes() for target in saved]  # the annex is untouched


def test_a_log_whose_content_is_elsewhere_stops_the_run(tmp_path):
    play_recorded(tmp_path, n_clips=2)
    annex(tmp_path, tmp_path / "s1_clips_progress.csv").unlink()
    (tmp_path / "s1_clips.csv").unlink()
    with pytest.raises(FileNotFoundError, match="get-output-dataset"):
        play_recorded(tmp_path, n_clips=3)
    assert (tmp_path / "s1_decisions.csv").is_file()  # the other logs are not dropped


def test_the_clip_table_counts_frames(tmp_path):
    _, _, clips = play_recorded(tmp_path)
    assert (clips["frames"] > 4 * (clips["decisions"] - 1)).all()
    assert (clips["frames"] <= 4 * clips["decisions"]).all()


CLIPS = pd.DataFrame({
    "condition": "s1", "subject": "sub-01", "run_id": "ses-001_run-01",
    "clip_code": ["00101010000122", "00101010000578"], "scene_id": ["w1l1s0", "w1l1s1"],
    "outcome": ["died", "timeout"], "frames": [60, 120], "x_traveled": [50, 90],
})


def human_table(scenes_root):
    path = scenes_root / events_name("sub-01", "ses-001_run-01")
    path.parent.mkdir(parents=True)
    pd.DataFrame({
        "trial_type": ["gym-retro_game", "scene", "scene", "scene"],
        "scene_id": [None, "w1l1s0", "w1l1s1", "w1l1s2"],
        "onset": [0.013, 2.046, 9.646, 11.346], "duration": [None, 7.6, 1.7, 3.0],
        "frame_start": [None, 122, 578, 680], "frame_stop": [None, 578, 680, 860],
        "stim_file": ["rep.bk2", "a.bk2", "b.bk2", "c.bk2"],
        "clip_code": [None, "00101010000122", "00101010000578", "00101010000680"],
        "outcome": [None, "completed", "completed", "death"],
        "X_Traveled": [None, 138.0, 100.0, 20.0],
    }).to_csv(path, sep="\t", index=False)


def write_summary(dataset, clip_code, scene_id, **values):
    recording = dataset / recording_name("sub-01", "ses-001_run-01", scene_id, clip_code)
    recording.parent.mkdir(parents=True, exist_ok=True)
    recording.touch()
    recording.with_name(recording.stem + "_summary.json").write_text(json.dumps(values))
    return recording


def test_events_hold_the_agent_attempt_at_the_human_onset(tmp_path):
    scenes, dataset = tmp_path / "scenes", tmp_path / "dataset"
    human_table(scenes)
    recording = write_summary(dataset, "00101010000122", "w1l1s0", X_Traveled=41)
    assert summary_of(recording) == {"X_Traveled": 41}
    for _ in range(2):  # written twice: the second call replaces the first table
        (path,) = write_events(CLIPS, scenes, dataset)
    events = pd.read_csv(path, sep="\t", dtype={"clip_code": str})
    assert list(events["clip_code"]) == list(CLIPS["clip_code"])  # only the clips played
    assert list(events["onset"]) == [2.046, 9.646]
    assert list(events["outcome"]) == ["died", "timeout"]
    assert list(events["human_outcome"]) == ["completed", "completed"]
    assert list(events["frame_stop"]) == [182, 698]
    assert list(events["duration"]) == [1.0, 2.0]
    assert events["stim_file"][0] == recording.relative_to(dataset).as_posix()
    assert events["X_Traveled"][0] == 41 and pd.isna(events["X_Traveled"][1])


def test_replay_check_compares_frames_death_and_distance(tmp_path):
    write_summary(tmp_path, "00101010000122", "w1l1s0", StartFrame=122, EndFrame=182,
                  Lives_lost=1, X_Traveled=41)
    table = check_replays(CLIPS, tmp_path).set_index("clip_code")
    first, second = table.loc["00101010000122"], table.loc["00101010000578"]
    assert first["replayed"] and first["frames_agree"] and first["died_agrees"]
    assert first["x_difference"] == -9
    assert not second["replayed"] and pd.isna(second["frames_agree"])


def test_replay_check_leaves_an_attempt_that_ended_at_a_death_alone(tmp_path):
    # The recording stops at the first sign of the death: no life is lost in the replay.
    write_summary(tmp_path, "00101010000122", "w1l1s0", StartFrame=122, EndFrame=182,
                  Lives_lost=0, X_Traveled=41)
    clips = CLIPS.assign(death_kind=["pit", None])
    first = check_replays(clips, tmp_path).set_index("clip_code").loc["00101010000122"]
    assert first["frames_agree"] and pd.isna(first["died_agrees"])
