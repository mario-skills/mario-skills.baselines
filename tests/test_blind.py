"""The players that never look at the game."""

import numpy as np
import pandas as pd

from analysis.blind import HumanHabits, habits_table, play_blind, to_actions
from analysis.env import ToyClips
from analysis.prompts import ACTIONS


def test_buttons_become_the_nine_actions():
    held = [("", "NOOP"), ("R", "RIGHT"), ("RA", "RIGHT+A"), ("RB", "RIGHT+B"),
            ("RAB", "RIGHT+A+B"), ("L", "LEFT"), ("LA", "LEFT+A"), ("LB", "LEFT+B"),
            ("LAB", "LEFT+A"), ("A", "A"), ("B", "NOOP"), ("AB", "A"), ("LRB", "RIGHT+B")]
    arrays = [np.array([int(button in keys) for keys, _ in held]) for button in "ABLR"]
    assert [ACTIONS[action] for action in to_actions(*arrays)] == [name for _, name in held]


def test_habits_are_reproduced():
    # Always starts with NOOP, then RIGHT and RIGHT+B in turn.
    habits = habits_table([np.array([0, 1, 3, 1, 3, 1])] * 3)
    assert habits.set_index("after").loc["start", "NOOP"] == 3
    player = HumanHabits(habits, seed=0)
    drawn = [int(np.argmax(player.decide(None).probabilities)) for _ in range(6)]
    assert drawn == [0, 1, 3, 1, 3, 1]


def test_an_action_without_a_next_one_starts_again():
    player = HumanHabits(habits_table([np.array([0, 4])]), seed=0)
    assert [int(np.argmax(player.decide(None).probabilities)) for _ in range(4)] == [0, 4, 0, 4]


def test_each_player_plays_every_clip_at_each_try():
    habits = habits_table([np.array([0, 1, 1, 2, 3, 3])])
    first, again = (play_blind(ToyClips, {"n_clips": 2}, habits, tries=2, jobs=2)
                    for _ in range(2))
    assert first.groupby(["player", "try"]).size().tolist() == [2, 2, 2, 2]
    pd.testing.assert_frame_equal(first, again)
