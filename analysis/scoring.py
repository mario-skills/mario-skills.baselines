"""Which clips are played, and for how long at most (handbook decision 0022).

An experiment names its rules in `experiments:` of invoke.yaml:

- `clips: all`, or `first_per_scene`: the first clip of each scene, in the order in which
  the human played, which is how MariHA scores an agent;
- `limit: human`, MariHA's limit (the time the human took on that very clip), or `scene`:
  one limit per scene, a multiple of a quantile of the attempts that the same participant completed.

Nothing is played here.
"""

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd

FRAMES_PER_SECOND = 60
CLIP_RULES = ("all", "first_per_scene")
LIMIT_RULES = ("human", "scene")


def human_attempts(scenes_root, subject):
    """Every attempt of the participant: `scene_id`, `outcome` and `frames`.

    Stops when a table is missing: a limit computed from half of the attempts would look
    just like a good one.
    """
    paths = sorted(Path(scenes_root).glob(f"{subject}/ses-*/func/*_desc-scenes_events.tsv"))
    missing = [path for path in paths if not path.exists()]  # links to absent content
    if missing or not paths:
        raise FileNotFoundError(
            f"{len(missing) or 'all'} events table(s) of {subject} are not on this "
            f"machine: run `datalad get {subject}/ses-*/func` in {scenes_root}.")
    attempts = []
    for path in paths:
        table = pd.read_csv(path, sep="\t", dtype={"clip_code": str})
        table = table[(table["trial_type"] == "scene") & table["clip_code"].notna()]
        attempts.append(pd.DataFrame({
            "scene_id": table["scene_id"], "outcome": table["outcome"],
            "frames": (table["frame_stop"] - table["frame_start"]).astype(int)}))
    return pd.concat(attempts, ignore_index=True)


def scene_limits(attempts, quantile, multiplier):
    """One row per scene: the limit, and the completed human attempts it comes from."""
    completed = attempts[attempts["outcome"] == "completed"]
    frames = completed.groupby("scene_id")["frames"]
    table = pd.DataFrame({
        "completed_attempts": frames.size(), "median_frames": frames.median(),
        "quantile_frames": frames.quantile(quantile), "slowest_frames": frames.max()})
    table["quantile"], table["multiplier"] = quantile, multiplier
    table["limit_frames"] = np.ceil(multiplier * table["quantile_frames"]).astype(int)
    never = sorted(set(attempts["scene_id"]) - set(table.index))
    if never:
        raise ValueError(f"no completed human attempt, so no limit, for: {', '.join(never)}")
    return table.reset_index()


def select(clips, rule):
    """The clips to play, in the order given (the human's)."""
    if rule not in CLIP_RULES:
        raise ValueError(f"unknown clip rule: {rule!r} (expected one of {CLIP_RULES})")
    if rule == "all":
        return list(clips)
    first = {}
    for clip in clips:
        first.setdefault(clip.scene_id, clip)
    return list(first.values())


def with_limits(clips, limits):
    """The same clips, each with the limit of its scene. `human_frames` is not touched."""
    limited = []
    for clip in clips:
        if clip.scene_id not in limits:
            raise KeyError(f"no limit for scene {clip.scene_id}: run `invoke "
                           "clean-scene-limits`, then `invoke run-scene-limits`.")
        frames = int(limits[clip.scene_id])
        spec = clip.spec and dataclasses.replace(clip.spec, max_steps=frames)
        limited.append(dataclasses.replace(clip, max_frames=frames, spec=spec))
    return limited
