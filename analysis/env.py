"""The game, one clip at a time, in colour.

Two environments with the same small interface:

- `MarioClips`: MariHA's scene environment and curriculum, with its action and
  frame-skip wrappers but without its grayscale, resize and frame-stack wrappers.
- `ToyClips`: a made-up side-scroller that needs no data. It only exercises the
  plumbing (`--smoke` and the tests); nothing measured on it means anything.

Interface: `clips()` lists the clips; `reset(clip)` returns the first frame;
`step(action)` returns `(frame, reward, done, info)`, where `info` has `x_pos` and,
once done, `outcome` in {"completed", "died", "timeout"}, `frames`, the game frames
played, and `death_kind` (`pit`, `enemy`, or empty when nobody died or it is not known).
Frames are (H, W, 3) uint8. `recording(clip)` is the file that holds the recording of a
clip once it is played, or None for an environment that records nothing.
"""

import dataclasses
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from analysis.prompts import ACTIONS
from analysis.scoring import select

FRAME_SKIP = 4  # MariHA's: one decision is held for 4 frames


def use_mariha(mariha_dir, data_root):
    """Make the MariHA checkout importable. Call it before any `import mariha`."""
    # MariHA reads its data root from the environment when it is imported.
    os.environ["MARIHA_DATA_ROOT"] = str(Path(data_root).resolve())
    mariha_dir = str(Path(mariha_dir).resolve())
    if mariha_dir not in sys.path:
        sys.path.insert(0, mariha_dir)


@dataclass
class Clip:
    clip_code: str
    scene_id: str
    subject: str
    run_id: str
    run_index: int
    max_frames: int           # the attempt is cut after this many game frames
    human_outcome: str
    spec: object = None       # MariHA's EpisodeSpec, for MarioClips
    human_frames: int = None  # what the human took on this clip

    def __post_init__(self):
        if self.human_frames is None:  # MariHA's rule: the limit is the human's time
            self.human_frames = self.max_frames


def limited(clips, limits):
    """The same clips, each with the limit of its scene. `human_frames` is not touched."""
    from mariha.eval.limits import with_limits

    try:
        specs = with_limits([clip.spec for clip in clips], limits)
    except KeyError as error:
        raise KeyError(f"{error.args[0]}: run `invoke clean-scene-limits`, then "
                       "`invoke run-scene-limits`.") from error
    return [dataclasses.replace(clip, max_frames=spec.max_steps, spec=spec)
            for clip, spec in zip(clips, specs)]


def recording_name(subject, run_id, scene_id, clip_code):
    """Where the recording of one attempt goes, inside the dataset of an experiment.

    The tree and names of mario.scenes, with the `run` entity of MariHA's model
    replays (handbook decision 0020): `sub-01/ses-001/gamelogs/
    sub-01_ses-001_task-mario_run-01_level-w1l1_scene-0_clip-<code>.bk2`.
    """
    session, run = run_id.split("_")
    level, scene = scene_id.rsplit("s", 1)
    name = (f"{subject}_{session}_task-mario_{run}_level-{level}_scene-{int(scene)}"
            f"_clip-{clip_code}.bk2")
    return Path(subject) / session / "gamelogs" / name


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
            info.update(outcome=outcome, frames=self._frames,
                        death_kind="enemy" if outcome == "died" else "")
        return self._frame(), float(dx), outcome is not None, info

    def recording(self, clip):
        return None  # a made-up game has no emulator to record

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
    `record_dir` is the folder of a condition in the dataset of an experiment
    (`cond-s1/`, handbook decision 0020): with it, every attempt is recorded
    as one `.bk2` (the buttons, and the state the clip starts from), named by
    `recording_name`. Without it nothing is recorded.
    `clip_rule`, `clips_per_scene` and `limits` (frames by scene, None for the human's time
    on each clip) are the rules of the experiment: see `analysis/scoring.py`.
    `end_on_death` ends an attempt at the first sign of a death (MariHA's option, handbook
    decision 0028), and tells its kind.
    """

    def __init__(self, mariha_dir, data_root, subject, n_runs=None, max_clips=None,
                 record_dir=None, clip_rule="all", clips_per_scene=None, limits=None,
                 end_on_death=False):
        mariha_dir, data_root = Path(mariha_dir).resolve(), Path(data_root).resolve()
        for path, what in ((mariha_dir / "mariha", "the MariHA checkout"),
                           (data_root / "mario.scenes", "the mario.scenes dataset"),
                           (data_root / "mario", "the ROM integration")):
            if not path.exists():
                raise FileNotFoundError(
                    f"{path} is missing ({what}). Run `invoke fetch` first: "
                    "see source_data/CONTENT.md.")
        use_mariha(mariha_dir, data_root)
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
        clips = [
            Clip(spec.clip_code, spec.scene_id, spec.subject, spec.run_id, spec.run_index,
                 spec.max_steps, spec.outcome, spec)
            for spec in specs
        ]
        clips = select(clips, clip_rule, clips_per_scene)[:max_clips]
        self._clips = clips if limits is None else limited(clips, limits)
        self._scene_id, self._scene_env, self._env = None, None, None
        self._record_dir = Path(record_dir).resolve() if record_dir else None
        # The emulator writes its movie here; a finished one is moved to the dataset.
        self._scratch = Path(tempfile.mkdtemp(prefix="bk2-")) if record_dir else None
        self._clip = None
        self._end_on_death = end_on_death

    def clips(self):
        return list(self._clips)

    def recording(self, clip):
        if self._record_dir is None:
            return None
        return self._record_dir / recording_name(clip.subject, clip.run_id, clip.scene_id,
                                                 clip.clip_code)

    def _start_recording(self):
        """Arm the emulator: its next reset opens a new movie, and only that one.

        A clip that was cut short leaves an open movie behind: it is closed and
        thrown away first.
        """
        emulator = self._scene_env.unwrapped
        emulator.stop_record()
        for leftover in self._scratch.glob("*.bk2"):
            leftover.unlink()
        emulator.auto_record(str(self._scratch))

    def _keep_recording(self):
        """Close the movie of the clip that just ended and move it to the dataset."""
        self._scene_env.unwrapped.stop_record()
        movies = sorted(self._scratch.glob("*.bk2"))
        if len(movies) != 1:
            raise RuntimeError(f"expected one recording for clip {self._clip.clip_code}, "
                               f"found {len(movies)} in {self._scratch}")
        target = self.recording(self._clip)
        target.parent.mkdir(parents=True, exist_ok=True)
        # An earlier recording may be a link into the annex: replace the link, not
        # the file it points to.
        if target.is_symlink() or target.exists():
            target.unlink()
        shutil.move(str(movies[0]), str(target))

    def _build(self, scene_id):
        """One emulator per process: close the previous scene's before opening the next."""
        from mariha.env.scene import SceneEnv
        from mariha.env.wrappers.action import ActionWrapper
        from mariha.env.wrappers.observation import FrameSkipWrapper

        self._close_emulator()
        self._scene_env = SceneEnv(
            scene_id=scene_id,
            exit_point=self._metadata[scene_id]["exit_point"],
            stimuli_path=self._data_root / "mario",
            end_on_death=self._end_on_death,
        )
        self._env = FrameSkipWrapper(ActionWrapper(self._scene_env), n_skip=FRAME_SKIP)
        self._scene_id = scene_id

    def reset(self, clip):
        if clip.scene_id != self._scene_id:
            self._build(clip.scene_id)
        if self._record_dir is not None:
            self._start_recording()
        frame, _ = self._env.reset(episode_spec=clip.spec)
        self._clip = clip
        return np.asarray(frame, dtype=np.uint8)

    def step(self, action):
        frame, reward, terminated, truncated, raw = self._env.step(int(action))
        info = {"x_pos": int(raw["x_pos"])}
        if terminated:
            info["outcome"] = "completed" if self._scene_env.episode_stats.cleared else "died"
        elif truncated:
            info["outcome"] = "timeout"
        if terminated or truncated:
            info["frames"] = int(self._scene_env.episode_stats.steps)
            info["death_kind"] = raw.get("death_kind") or ""
            if self._record_dir is not None:
                self._keep_recording()
        return np.asarray(frame, dtype=np.uint8), float(reward), terminated or truncated, info

    def _close_emulator(self):
        if self._env is not None:
            self._scene_env.unwrapped.stop_record()
            self._env.close()
        self._scene_id, self._scene_env, self._env = None, None, None

    def close(self):
        self._close_emulator()
        if self._scratch is not None:
            shutil.rmtree(self._scratch, ignore_errors=True)
            self._scratch = None
