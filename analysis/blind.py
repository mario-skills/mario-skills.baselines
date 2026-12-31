"""Players that never look at the game: the controls of handbook decision 0022.

They call no model and cost nothing, so each plays every clip several times.

- `human_habits`: the buttons of one participant, held as they hold them. The next action
  is drawn from what the participant did after the same action (a Markov chain).
- `random_right`: the stub of System 1, random buttons that lean right. Its frequencies
  are arbitrary; it is a second reference, not a model of anyone.
"""

import contextlib
import io
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.loop import Settings, play
from analysis.prompts import ACTIONS
from analysis.system1 import Decision, StubSystem1

FRAMES_PER_DECISION = 4
# Each player, and how its folders are named in the dataset: `cond-blindhuman0/` is try 0.
PLAYERS = {"human_habits": "blindhuman", "random_right": "blindrandom"}


def conditions(tries):
    """The condition of every try, by (player, try): one folder of recordings each."""
    return {(player, number): f"{label}{number}"
            for player, label in PLAYERS.items() for number in range(tries)}


def to_actions(a, b, left, right):
    """The buttons of a human as MariHA's nine actions, one array each of 0 and 1.

    Where there is no such action, the nearest one: A+B without a direction is A,
    LEFT+A+B is LEFT+A, both directions at once count as right, and DOWN is ignored.
    """
    index = {name: number for number, name in enumerate(ACTIONS)}
    rightward = np.array([index["RIGHT"], index["RIGHT+A"], index["RIGHT+B"], index["RIGHT+A+B"]])
    leftward = np.array([index["LEFT"], index["LEFT+A"], index["LEFT+B"], index["LEFT+A"]])
    still = np.array([index["NOOP"], index["A"], index["NOOP"], index["A"]])
    pressed = a + 2 * b
    return np.where(right == 1, rightward[pressed],
                    np.where(left == 1, leftward[pressed], still[pressed]))


def human_sequences(scenes_root, subject, sessions):
    """The actions of the participant in every clip, one per decision (every 4 frames)."""
    sequences = []
    for session in sessions:
        folder = Path(scenes_root) / subject / session / "gamelogs"
        paths = sorted(folder.glob("*_variables.json"))
        if not paths:
            raise FileNotFoundError(f"no game variables (*_variables.json) in {folder}: the "
                                    "session is not unpacked on this machine.")
        for path in paths:
            values = json.loads(path.read_text())
            buttons = [np.array(values[name]).astype(int)[::FRAMES_PER_DECISION]
                       for name in ("A", "B", "LEFT", "RIGHT")]
            sequences.append(to_actions(*buttons))
    return sequences


def habits_table(sequences):
    """How many times each action came first (row `start`), and followed each action."""
    size = len(ACTIONS)
    counts = np.zeros((size + 1, size), dtype=int)
    for actions in sequences:
        counts[size, actions[0]] += 1
        np.add.at(counts, (actions[:-1], actions[1:]), 1)
    table = pd.DataFrame(counts, columns=ACTIONS)
    table.insert(0, "after", [*ACTIONS, "start"])
    return table


class HumanHabits:
    """Draws each action from what the participant did after the previous one."""

    name = "human_habits"

    def __init__(self, habits, seed=0):
        counts = habits.set_index("after")[ACTIONS].to_numpy(dtype=float)
        totals = counts.sum(axis=1, keepdims=True)
        # An action the participant never held: start again.
        self._next = np.where(totals > 0, counts / np.maximum(totals, 1),
                              counts[-1] / counts[-1].sum())
        self._rng, self._last = np.random.default_rng(seed), len(ACTIONS)

    def decide(self, frames_png, hint=None):
        self._last = self._rng.choice(len(ACTIONS), p=self._next[self._last])
        return Decision(np.eye(len(ACTIONS))[self._last], 0.0, 0)


def play_once(env_class, env_options, player, habits, seed, wait_first=False):
    """One try of one player on every clip: its clip table. Runs in a process of its own."""
    system = HumanHabits(habits, seed) if player == "human_habits" else StubSystem1(seed)
    with tempfile.TemporaryDirectory(prefix="blind-") as folder:
        paths = [Path(folder) / f"{kind}.csv" for kind in ("decisions", "hints", "clips")]
        with contextlib.redirect_stdout(io.StringIO()):  # one line per clip otherwise
            play(env_class(**env_options), system, None, None,
                 Settings("blind", 1, 1, 1, 1, wait_first), *paths)
        clips = pd.read_csv(paths[2], dtype={"clip_code": str})
    clips = clips[["subject", "run_id", "clip_code", "scene_id", "human_outcome", "outcome",
                   "death_kind", "decisions", "frames", "x_traveled", "human_frames",
                   "frame_limit", "within_human_time"]]
    clips.insert(0, "try", seed)
    clips.insert(0, "player", player)
    return clips


def play_blind(env_class, env_options, habits, tries, jobs, record_dirs=None,
               wait_first=False):
    """Every player, `tries` times: one row per player, try and clip.

    `record_dirs` gives the folder of recordings of each (player, try); None records nothing.
    """
    def options(key):
        return env_options if record_dirs is None else {
            **env_options, "record_dir": record_dirs[key]}

    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(play_once, env_class, options(key), key[0], habits, key[1],
                               wait_first)
                   for key in conditions(tries)]
        return pd.concat([future.result() for future in futures], ignore_index=True)
