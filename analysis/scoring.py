"""Which clips are played, and for how long at most (handbook decision 0022).

An experiment names its rules in `experiments:` of invoke.yaml:

- `clips: all`, or `first_per_scene`: the first clip of each scene, in the order in which
  the human played, which is how MariHA scores an agent by default; or `spread_per_scene`:
  `clips_per_scene` clips spaced evenly over those of the scene, chosen by MariHA
  (`mariha/eval/spawns.py`). A scene with fewer clips plays each of them once;
- `limit: human`, MariHA's limit (the time the human took on that very clip), or `scene`:
  one limit per scene, a multiple of a quantile of the attempts that the same participant completed.

The limits themselves are computed and applied by MariHA (`mariha/eval/limits.py`).
Nothing is played here.
"""

FRAMES_PER_SECOND = 60
CLIP_RULES = ("all", "first_per_scene", "spread_per_scene")
LIMIT_RULES = ("human", "scene")


def select(clips, rule, per_scene=None):
    """The clips to play, in the order given (the human's).

    `per_scene` is the number of clips of each scene, for `spread_per_scene` only, which
    needs MariHA to be importable (`use_mariha`).
    """
    if rule not in CLIP_RULES:
        raise ValueError(f"unknown clip rule: {rule!r} (expected one of {CLIP_RULES})")
    if rule == "all":
        return list(clips)
    if rule == "spread_per_scene":
        if not per_scene:
            raise ValueError("spread_per_scene needs `clips_per_scene:` in invoke.yaml.")
        from mariha.eval.spawns import spawns_by_scene

        chosen = {clip.clip_code
                  for spawns in spawns_by_scene(clips, per_scene, "spread").values()
                  for clip in spawns}
        return [clip for clip in clips if clip.clip_code in chosen]
    first = {}
    for clip in clips:
        first.setdefault(clip.scene_id, clip)
    return list(first.values())
