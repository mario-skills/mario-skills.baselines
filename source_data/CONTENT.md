# Source Data

After `invoke fetch`, this folder holds:

- `mariha/` — a checkout of [MariHA](https://github.com/courtois-neuromod/MariHA), the
  benchmark, at the commit given under `files:` in `invoke.yaml`. Cloned by
  `invoke fetch-mariha`, or a symlink to an existing checkout (`--source`). Only its
  environment, its curriculum and its limits by scene (module `mariha.eval.limits`) are
  imported; its agents are not used.
- `mario_data/` — a symlink to a folder that holds `mario/` (the ROM integration of
  Super Mario Bros, from `mario.stimuli`) and `mario.scenes/` (the scene clips of the
  CNeuroMod `mario` dataset, with their start states). Linked by
  `invoke fetch-mario-data --source /path`.
- `MANIFEST.json` — what each asset resolved to, with the paths of this machine. Written
  by `invoke fetch`.

Nothing here is tracked in git.

## Access

`mario_data/` is **restricted and is never downloaded by this project**. The ROM
integration is in a private repository, and `mario.scenes` is a DataLad dataset of
CNeuroMod. A person without access sees a warning from `invoke fetch` and can only run
the smoke test (`invoke run-smoke`), which uses a made-up game. This is expected: it is
not a broken pipeline.
