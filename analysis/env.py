"""The game, one clip at a time, in colour.

Two environments with the same small interface:

- `MarioClips`: MariHA's scene environment and curriculum, with its action and
  frame-skip wrappers but without its grayscale, resize and frame-stack wrappers.
- `ToyClips`: a made-up side-scroller that needs no data. It only exercises the
  plumbing (`--smoke` and the tests); nothing measured on it means anything.

Interface: `clips()` lists the clips; `reset(clip)` returns the first frame;
`step(action)` returns `(frame, reward, done, info)`, where `info` has `x_pos` and,
once done, `outcome` in {"completed", "died", "timeout"}. Frames are (H, W, 3) uint8.
"""

import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from analysis.prompts import ACTIONS

FRAME_SKIP = 4  # MariHA's: one decision is held for 4 frames


@dataclass
class Clip:
    clip_code: str
    scene_id: str
    subject: str
    run_id: str
    run_index: int
    max_frames: int
    human_outcome: str
    spec: object = None  # MariHA's EpisodeSpec, for MarioClips


class ToyClips:
    """Made-up clips: walk right over a few obstacles that kill unless jumped."""

    HEIGHT, WIDTH = 224, 240

    def __init__(self, n_clips=3, max_frames=160, seed=0):
        rng = np.random.default_rng(seed)
        self._clips, self._obstacles = [], {}
        for index in range(n_clips):
            code = f"toy{index:03d}"
            self._clips.append(Clip(code, f"toy-s{index}", "sub-toy", "ses-toy_run-01", 0,
                                    max_frames, "completed"))
            self._obstacles[code] = sorted(rng.choice(np.arange(40, 200), 3, replace=False))

    def clips(self):
        return list(self._clips)

    def reset(self, clip):
        self._clip, self._x, self._frames, self._air = clip, 0, 0, 0
        return self._frame()

    def step(self, action):
        name = ACTIONS[action]
        dx = (2 if "+B" in name else 1) * (("RIGHT" in name) - ("LEFT" in name))
        if name.endswith("A") and self._air == 0:
            self._air = 5
        outcome = None
        for _ in range(FRAME_SKIP):
            self._x = max(0, self._x + dx)
            self._frames += 1
            if self._air == 0 and self._x in self._obstacles[self._clip.clip_code]:
                outcome = "died"
            elif self._x >= self.WIDTH - 16:
                outcome = "completed"
            elif self._frames >= self._clip.max_frames:
                outcome = "timeout"
            if outcome:
                break
        self._air = max(0, self._air - 1)
        info = {"x_pos": self._x}
        if outcome:
            info["outcome"] = outcome
        return self._frame(), float(dx), outcome is not None, info

    def _frame(self):
        frame = np.full((self.HEIGHT, self.WIDTH, 3), (92, 148, 252), dtype=np.uint8)
        frame[200:] = (200, 76, 12)
        for x in self._obstacles[self._clip.clip_code]:
            frame[184:200, x:x + 8] = (0, 0, 0)
        top = 168 if self._air else 184
        frame[top:top + 16, self._x:self._x + 12] = (216, 40, 0)
        return frame

    def close(self):
        pass


class MarioClips:
    """The clips of one subject, played in MariHA's scene environment.

    `mariha_dir` is a checkout of MariHA (source_data/mariha, see `invoke fetch`).
    `data_root` holds `mario/` (the ROM integration) and `mario.scenes/`.
    """

    def __init__(self, mariha_dir, data_root, subject, n_runs=None, max_clips=None):
        mariha_dir, data_root = Path(mariha_dir).resolve(), Path(data_root).resolve()
        for path, what in ((mariha_dir / "mariha", "the MariHA checkout"),
                           (data_root / "mario.scenes", "the mario.scenes dataset"),
                           (data_root / "mario", "the ROM integration")):
            if not path.exists():
                raise FileNotFoundError(
                    f"{path} is missing ({what}). Run `invoke fetch` first: "
                    "see source_data/CONTENT.md.")
        # MariHA reads its data root from the environment when it is imported.
        os.environ["MARIHA_DATA_ROOT"] = str(data_root)
        sys.path.insert(0, str(mariha_dir))
        from mariha.curriculum.loader import load_curriculum
        from mariha.env.scenario_gen import load_metadata
        from mariha.env.wrappers.action import ACTION_NAMES

        if list(ACTION_NAMES) != ACTIONS:
            raise RuntimeError("MariHA's actions differ from analysis/prompts.py: "
                               f"{ACTION_NAMES}")
        self._data_root = data_root
        self._metadata = load_metadata()
        specs = load_curriculum(subject, scenes_root=data_root / "mario.scenes")
        if n_runs is not None:
            specs = [spec for spec in specs if spec.run_index < n_runs]
        if max_clips is not None:
            specs = specs[:max_clips]
        self._clips = [
            Clip(spec.clip_code, spec.scene_id, spec.subject, spec.run_id, spec.run_index,
                 spec.max_steps, spec.outcome, spec)
            for spec in specs
        ]
        self._scene_id, self._scene_env, self._env = None, None, None

    def clips(self):
        return list(self._clips)

    def _build(self, scene_id):
        """One emulator per process: close the previous scene's before opening the next."""
        from mariha.env.scene import SceneEnv
        from mariha.env.wrappers.action import ActionWrapper
        from mariha.env.wrappers.observation import FrameSkipWrapper

        self.close()
        self._scene_env = SceneEnv(
            scene_id=scene_id,
            exit_point=self._metadata[scene_id]["exit_point"],
            stimuli_path=self._data_root / "mario",
        )
        self._env = FrameSkipWrapper(ActionWrapper(self._scene_env), n_skip=FRAME_SKIP)
        self._scene_id = scene_id

    def reset(self, clip):
        if clip.scene_id != self._scene_id:
            self._build(clip.scene_id)
        frame, _ = self._env.reset(episode_spec=clip.spec)
        return np.asarray(frame, dtype=np.uint8)

    def step(self, action):
        frame, reward, terminated, truncated, raw = self._env.step(int(action))
        info = {"x_pos": int(raw["x_pos"])}
        if terminated:
            info["outcome"] = "completed" if self._scene_env.episode_stats.cleared else "died"
        elif truncated:
            info["outcome"] = "timeout"
        return np.asarray(frame, dtype=np.uint8), float(reward), terminated or truncated, info

    def close(self):
        if self._env is not None:
            self._env.close()
        self._scene_id, self._scene_env, self._env = None, None, None
