"""The plumbing, on the made-up game with stub models."""

import numpy as np
import pandas as pd
import pytest

from analysis import prompts, usage
from analysis.env import ToyClips
from analysis.loop import ADDED_COLUMNS, HINT_COLUMNS, Settings, play
from analysis.system1 import Decision, StubSystem1
from analysis.system2 import StubSystem2
from analysis.trigger import confidence, entropy, make_triggers


def run(tmp_path, name, with_system2):
    settings = Settings(name, 2, 1, 2, 1)
    paths = [tmp_path / f"{name}_{kind}.csv" for kind in ("decisions", "hints", "clips")]
    play(ToyClips(n_clips=2), StubSystem1(seed=0), StubSystem2() if with_system2 else None,
         make_triggers(0.6, 5) if with_system2 else None, settings, *paths)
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
    triggers = make_triggers(threshold=0.5, refractory=3)
    fired = [triggers.fire(0.2, step) for step in range(8)]
    assert fired == ["confidence", "", "", "", "confidence", "", "", ""]
    assert not triggers.fire(0.9, 20)


class Motionless:
    """Sure of itself, and never moves."""

    name = "motionless"

    def decide(self, frames_png, hint=None):
        return Decision(np.eye(len(prompts.ACTIONS))[0], 0.0, 0)


class ListeningSystem2(StubSystem2):
    def __init__(self):
        self.stuck = []

    def advise(self, frames_png, probabilities, stuck=False, start=False):
        self.stuck.append(stuck)
        return super().advise(frames_png, probabilities, stuck, start)


def play_motionless(tmp_path, stuck):
    paths = [tmp_path / f"s1s2_{kind}.csv" for kind in ("decisions", "hints", "clips")]
    system2 = ListeningSystem2()
    play(ToyClips(n_clips=2), Motionless(), system2, make_triggers(0.6, 5, stuck),
         Settings("s1s2", 2, 1, 2, 1), *paths)
    return [pd.read_csv(path) for path in paths], system2


def test_a_stuck_player_calls_system2(tmp_path):
    (decisions, hints, clips), system2 = play_motionless(
        tmp_path, {"window": 10, "min_pixels": 8})
    # 40 decisions per clip; 11 positions are needed to judge, then one call in 6.
    # The first steps of the second clip are silent: positions are forgotten between clips.
    for _, clip in hints.groupby("clip_code"):
        assert list(clip["step"]) == [11, 17, 23, 29, 35]
    assert set(hints["trigger"]) == {"stuck"} and all(system2.stuck)
    assert list(hints.columns) == HINT_COLUMNS
    assert (decisions["trigger"].notna() == decisions["triggered"]).all()


def test_the_stuck_trigger_can_be_turned_off(tmp_path):
    (_, hints, _), _ = play_motionless(tmp_path, None)
    assert hints.empty


def test_a_player_that_advances_is_not_stuck():
    triggers = make_triggers(None, 3, {"window": 4, "min_pixels": 8})
    fired = []
    for step in range(20):
        fired.append(triggers.fire(0.0, step))
        triggers.observe(2 * step)  # exactly 8 pixels in 4 decisions
    assert not any(fired)


def test_both_triggers_share_one_refractory_period():
    triggers = make_triggers(0.5, 3, {"window": 2, "min_pixels": 8})
    fired = []
    for step in range(9):
        fired.append(triggers.fire(0.9 if step == 4 else 0.2, step))
        triggers.observe(0)
    assert fired == ["confidence", "", "", "", "stuck", "", "", "", "both"]


def test_the_call_at_the_start_shares_the_refractory_period():
    triggers = make_triggers(0.5, 3, start=True)
    assert triggers.opens()
    assert [triggers.fire(0.2, step) for step in range(6)] == ["", "", "", "", "confidence", ""]
    assert not make_triggers(0.5, 3).opens()  # off by default


def test_system2_speaks_before_system1_decides(tmp_path):
    order = []

    class Player(StubSystem1):
        def decide(self, frames_png, hint=None):
            order.append(("system1", hint))
            return super().decide(frames_png, hint)

    class Coach(StubSystem2):
        def advise(self, frames_png, probabilities, stuck=False, start=False):
            order.append(("system2", start, probabilities is None))
            return super().advise(frames_png, probabilities, stuck, start)

    paths = [tmp_path / f"{kind}.csv" for kind in ("decisions", "hints", "clips")]
    play(ToyClips(1), Player(seed=0), Coach(), make_triggers(None, 5, start=True),
         Settings("s1s2", 2, 1, 2, 1), *paths)
    decisions, hints, clips = map(pd.read_csv, paths)
    assert order[0] == ("system2", True, True) and len(hints) == 1
    assert all(who == "system1" and hint for who, hint in order[1:])  # always with a hint
    assert clips["s1_calls"].item() == len(decisions) == len(order) - 1  # decides only once
    assert (decisions["hint_id"] == 1).all()
    assert decisions["trigger"].fillna("").tolist() == ["start"] + [""] * (len(decisions) - 1)


class Still(ToyClips):
    """Keeps every action, and can end during the wait."""

    def __init__(self, ends_at_once=False):
        super().__init__(1)
        self.actions, self._ends_at_once = [], ends_at_once

    def step(self, action):
        self.actions.append(action)
        frame, reward, done, info = super().step(action)
        if self._ends_at_once:
            done, info = True, {**info, "outcome": "died", "frames": 1, "death_kind": "pit"}
        return frame, reward, done, info


def play_after_a_wait(tmp_path, env):
    shown = []

    class Watching(StubSystem1):
        def decide(self, frames_png, hint=None):
            shown.append(len(frames_png))
            return super().decide(frames_png, hint)

    paths = [tmp_path / f"{kind}.csv" for kind in ("decisions", "hints", "clips")]
    play(env, Watching(seed=0), None, None, Settings("s1", 2, 1, 2, 1, wait_first=True), *paths)
    return shown, pd.read_csv(paths[0]), pd.read_csv(paths[2])


def test_the_game_runs_for_one_decision_before_anyone_plays(tmp_path):
    env = Still()
    shown, decisions, clips = play_after_a_wait(tmp_path, env)
    assert set(shown) == {2}  # from the first decision on
    assert env.actions == [0, *decisions["action"]]  # no button, then the player
    assert decisions["step"].iloc[0] == 0 and clips["decisions"].item() == len(decisions)


def test_a_clip_that_ends_during_the_wait_is_still_logged(tmp_path):
    env = Still(ends_at_once=True)
    _, decisions, clips = play_after_a_wait(tmp_path, env)
    assert env.actions == [0]  # the game is not touched after its end
    assert len(decisions) == 1 and clips["outcome"].item() == "died"
    assert clips["death_kind"].item() == "pit"


class ListeningMemory:
    def __init__(self):
        self.events, self.played = [], []

    def on_task_start(self, task_idx, run_id):
        self.events.append(("start", run_id))

    def on_episode_start(self, clip):
        self.events.append(("play", clip.clip_code))

    def on_episode_end(self, clip, played):
        self.events.append(("played", clip.clip_code))
        self.played.append(played)

    def on_task_end(self, task_idx):
        self.events.append(("end", task_idx))


class TwoRuns(ToyClips):
    """Four made-up clips: two in each of two runs."""

    def __init__(self, n_clips=4):
        super().__init__(n_clips=n_clips)
        for index, clip in enumerate(self._clips):
            clip.run_index, clip.run_id = index // 2, f"ses-toy_run-0{index // 2 + 1}"


def play_with_memory(tmp_path, n_clips=4, last_task_ends=True):
    memory = ListeningMemory()
    play(TwoRuns(n_clips), StubSystem1(seed=0), StubSystem2(), make_triggers(0.6, 5, start=True),
         Settings("s1s2", 2, 1, 2, 1),
         *[tmp_path / f"s1s2_{kind}.csv" for kind in ("decisions", "hints", "clips")],
         memory=memory, last_task_ends=last_task_ends)
    return memory


def test_a_memory_is_told_of_every_clip_and_run_boundary(tmp_path):
    memory = play_with_memory(tmp_path)
    codes = [f"toy00{number}" for number in range(4)]
    clip = {code: [("play", code), ("played", code)] for code in codes}
    assert memory.events == [("start", "ses-toy_run-01"), *clip["toy000"], *clip["toy001"],
                             ("end", 0), ("start", "ses-toy_run-02"), *clip["toy002"],
                             *clip["toy003"], ("end", 1)]
    for played in memory.played:
        assert len(played.seen) == len(played.rows) + 1  # one per decision, then the last
        assert played.hints[0]["trigger"] == "start"
        assert (played.death_kind == "enemy") == (played.rows[-1]["outcome"] == "died")


def test_a_run_cut_short_stays_open_and_is_ended_when_resumed(tmp_path):
    memory = play_with_memory(tmp_path, n_clips=1, last_task_ends=False)
    assert ("end", 0) not in memory.events
    resumed = play_with_memory(tmp_path)
    assert ("play", "toy000") not in resumed.events
    assert resumed.events.index(("end", 0)) < resumed.events.index(("play", "toy002"))


def test_older_logs_are_resumed_with_the_trigger_column(tmp_path):
    whole = run(tmp_path, "s1s2", with_system2=True)
    paths = [tmp_path / f"s1s2_{kind}.csv" for kind in ("decisions", "hints")]
    for path in paths:  # as written before the column existed, with the first clip only
        log = pd.read_csv(path, dtype=str, keep_default_na=False).drop(columns="trigger")
        log[log["clip_code"] == "toy000"].to_csv(path, index=False)
    progress = tmp_path / "s1s2_clips_progress.csv"
    pd.read_csv(progress, dtype=str).iloc[:1].to_csv(progress, index=False)
    (tmp_path / "s1s2_clips.csv").unlink()
    resumed = run(tmp_path, "s1s2", with_system2=True)
    for table, before in zip(resumed[:2], whole[:2]):
        assert list(table.columns) == list(before.columns)
        assert set(table["clip_code"]) == {"toy000", "toy001"}
        assert table.loc[table["clip_code"] == "toy000", "trigger"].isna().all()
    assert set(resumed[1].loc[resumed[1]["clip_code"] == "toy001", "trigger"]) == {"confidence"}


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
    system1, system2, triggers = StubSystem1(seed=0), StubSystem2(), make_triggers(0.6, 5)
    try:
        play(env, system1, system2, triggers, settings, *paths)
    except Interrupted:
        assert not paths[2].is_file()  # the clip table marks a finished run
        play(env, system1, system2, triggers, settings, *paths)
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
