"""Which clips are played, and for how long at most (handbook decision 0022).

An experiment names its rules in `experiments:` of invoke.yaml:

- `clips: all`, or `first_per_scene`: the first clip of each scene, in the order in which
  the human played, which is how MariHA scores an agent;
- `limit: human`, MariHA's limit (the time the human took on that very clip), or `scene`:
  one limit per scene, a multiple of a quantile of the attempts that the same participant completed.

The limits themselves are computed and applied by MariHA (`mariha/eval/limits.py`).
Nothing is played here.
"""

FRAMES_PER_SECOND = 60
CLIP_RULES = ("all", "first_per_scene")
LIMIT_RULES = ("human", "scene")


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
