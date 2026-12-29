"""A clip table left by a shorter run does not lock the step: `play_condition`."""

import pandas as pd
import pytest
from invoke import Config, Context

import tasks


@pytest.fixture
def context(tmp_path):
    settings = Config(project_location=str(tasks.Path(tasks.__file__).parent))
    settings.load_project()
    settings["output_data_dir"] = str(tmp_path)
    return Context(settings)


def play(context, max_clips):
    tasks.play_condition(context, "s1", smoke=True, max_clips=max_clips)
    root = tasks.tables_root(context, smoke=True)
    return (pd.read_csv(root / "s1_clips.csv"),
            pd.read_csv(root / "logs" / "s1_decisions.csv"))


def test_a_longer_run_goes_on_from_the_clips_already_played(context):
    _, before = play(context, 2)
    root = tasks.tables_root(context, smoke=True)
    derived = [root / name for name in tasks.TABLES_FROM_CLIPS["s1"]]
    for path in (*derived, root / "costs.csv"):
        path.touch()
    clips, after = play(context, 4)
    assert list(clips["clip_code"]) == ["toy000", "toy001", "toy002", "toy003"]
    pd.testing.assert_frame_equal(after[:len(before)], before)  # not played again
    assert not any(path.exists() for path in derived)
    assert (root / "costs.csv").exists()


@pytest.mark.parametrize("max_clips", [3, 2])
def test_a_table_with_every_clip_asked_for_is_left_alone(context, capsys, max_clips):
    play(context, 3)
    path = tasks.tables_root(context, smoke=True) / "s1_clips.csv"
    written = path.stat().st_mtime_ns
    clips, _ = play(context, max_clips)
    assert len(clips) == 3 and path.stat().st_mtime_ns == written
    assert "Skipping s1" in capsys.readouterr().out
