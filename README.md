# mario-skills baselines

The slow and fast systems alone, with no memory and no consolidation: the baselines of
the [mario-skills](https://github.com/mario-skills) study, on the
[MariHA](https://github.com/courtois-neuromod/MariHA) benchmark. The design is decided
in the study's handbook (decision 0018), not here.

Two baselines play the same clips of human play, one decision every 4 frames:

1. **System 1 alone.** Gemini Decision 2 answers one multiple-choice question whose
   options are MariHA's nine actions, and the most probable action is played.
2. **System 1 with System 2.** The same, and when the confidence of System 1 is low, or
   when Mario has not advanced for about 2 seconds, a Claude model looks at the recent
   frames and writes a short hint in words, which is added to the input of System 1. The
   game is paused during every call. `trigger: stuck: null` in `invoke.yaml` turns the
   second trigger off (handbook decisions 0018 and 0026).

The code is throw-away: small, modular and specific to this task. It is built on
[`invoke`](https://www.pyinvoke.org/) and [`airoh`](https://pypi.org/project/airoh/).

## Setup

```bash
uv sync
```

Credentials are read from the environment, never from a file of this repository:

- System 1: `GEMINI_API_KEY` (Gemini Developer API), or, with `system1: backend: vertex`
  in `invoke.yaml`, `gcloud auth application-default login` (Vertex AI) and the project in
  `GOOGLE_CLOUD_PROJECT`.
- System 2: `ant auth login`, or `ANTHROPIC_API_KEY`
  ([ant CLI](https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart)).

### Your private settings, in one file

Two values are yours and must not be published: where the datasets are pushed, and the
Google Cloud project. Keep them in a file outside every repository, so that no `git add`
can publish it and no cleaning task can delete it:

```bash
mkdir -p ~/.config/mario-skills
touch ~/.config/mario-skills/env
chmod 600 ~/.config/mario-skills/env      # only you can read it
```

Open it in an editor and write these two lines:

```bash
export MARIO_SKILLS_STORE=ssh://<host>/<absolute path to a folder>
export GOOGLE_CLOUD_PROJECT=<your Google Cloud project>
```

Load it in each terminal you work in, before the tasks (and before `claude`, which sees
only the variables set when it starts):

```bash
source ~/.config/mario-skills/env
```

- `MARIO_SKILLS_STORE` is the *parent* folder: the name of the dataset is added to it
  (`<folder>/pilot-02`). `create-output-dataset` creates the folders that are missing.
  The host needs `git-annex`, and must be a place where the Mario data may live.
- No API key goes in this file.

## Use

```bash
uv run invoke run-smoke                                  # no key, no data, no cost
uv run invoke fetch --mario-data-source /path/to/data    # MariHA's code, link to the data
uv run invoke create-output-dataset --name pilot-03      # once per experiment: see "Recordings"
uv run invoke run --max-clips 5                          # a first look: calls both APIs
uv run invoke run --subject sub-03                       # every clip of one subject
uv run invoke run-costs --subject sub-03                 # what it cost so far
```

The tables of each subject have their own folder,
`output_data/tables/<experiment>/<subject>/`. `--subject` and `--experiment` default to
`subject` and `experiment` in `invoke.yaml`.

`invoke run` calls paid APIs. Every step is skipped when its output exists (`run-s1` and
`run-s1s2`: when it holds every clip asked for, see "Long runs"). After editing code or
`invoke.yaml`, use `invoke clean-{name}` for one step or `invoke run --force` for all of
them.

The models, the clips, the frames sent, the triggers, the retry, the prices, the forecast
and the probes are set in `invoke.yaml`. Every word sent to a model is in `analysis/prompts.py`.

### Before paying for System 2

```bash
uv run invoke run-s2-forecast     # calls and dollars, from the log of run-s1: no paid call
uv run invoke run-hint-probe      # does System 1 follow a hint? System 1 only, a few cents
uv run invoke run-s1s2 --max-clips 3
```

The forecast replays the triggers over the decisions of System 1 alone. Its input tokens
are counted by the Claude API; its output tokens are a setting
(`forecast: s2_output_tokens`), the mean measured on the calls of `pilot-03`.
Once hints change the play, the real counts will differ.

## Recordings

Every attempt of the agent is recorded as one `.bk2` file (the buttons, and the state
the clip starts from), so that it can be replayed as a video (handbook decision 0020).
The recordings of an **experiment** (every subject and both conditions, with one set of
settings) live in a [datalad](https://www.datalad.org/) dataset of their own, with the
decision logs. They are packed as MariHA and `mario.scenes` do, one uncompressed
`gamelogs.tar` per session, so that a push sends a few files and not thousands. The dataset is registered here as a subdataset under
`output_data/`: this repository records its commit and carries none of its files. The
small tables stay in this repository.

```
output_data/pilot-03/                      the dataset of the experiment
  cond-s1/sub-01/ses-001/gamelogs.tar      recordings of the session (.bk2)
  cond-s1/sub-01/ses-001/gamelogs/         the same, loose, and their replays: this machine only
  cond-s1/sub-01/ses-001/func/             events tables
  cond-s1/sub-01/logs/                     decision log, hint log, progress file
  cond-s1s2/...                            the same, for the second baseline
output_data/tables/pilot-03/sub-01/        the tables, tracked in git
```

`experiment:` in `invoke.yaml` names the current experiment (`--experiment` overrides
it), `output_datasets:` declares the datasets, and `remotes:` says where they are pushed.

```bash
source ~/.config/mario-skills/env                       # where the datasets are pushed: see "Setup"
uv run invoke create-output-dataset --name pilot-03      # the dataset, its registration here, its remote
uv run invoke run-s1 --max-clips 2                       # records, then saves the dataset
uv run invoke run-replays                                # a video, a summary and the game variables per clip
uv run invoke run-replay-check                           # does the game replay exactly?
uv run invoke push-output-dataset --name pilot-03        # publishes the files to the remote
uv run invoke get-output-dataset --name pilot-03 --content   # in a fresh clone
```

- **A run needs its dataset to exist**, and says so otherwise: it creates nothing.
- **A run saves its own folder of the dataset when it ends or stops** (one subject, one
  condition: another subject can be running in the same dataset): one commit in the dataset, and one
  here that records it and touches nothing else. Nothing is pushed: `push-output-dataset`
  is the only task that sends files anywhere. Commit on a branch (`git checkout main` in
  a clone made by the paper hub, which is on a detached HEAD).
- **The loose `gamelogs/` folder is ignored by the dataset.** A run packs it before it
  saves, and unpacks what is missing from it before it starts. An archive whose recordings
  did not change is not rewritten. `pilot-02` was recorded before this: its recordings are
  saved one by one, with its first two videos and the frames that runs used to save.
- **Videos, summaries and game variables stay on the machine that made them.** On another
  one, `run-replays` makes them again.
- **A clip is skipped by a resumed run only when its recording is there too.**
- **Resuming on another machine needs the content of the logs and the archives**: a saved
  file is a link into the dataset's annex. `get-output-dataset --content` brings it, and the run says so.
- **`run-replays` uses `generate_replays.py` of `mario.scenes`**, in an environment of
  its own that uv builds (`replays:` in `invoke.yaml`). The first call downloads it.
- **The recordings embed restricted data** (the start state is cut from a human
  recording). Push them only where the Mario data may live.
- `clean-s1` and `clean-s1s2` remove the subject's folder of that condition from the
  dataset, logs included; what was saved stays in the dataset's history.
- A `--smoke` run records nothing.

## Which clips, and for how long

Each experiment names its rules under `experiments:` in `invoke.yaml` (handbook decision
0022):

- `pilot-02` plays every clip, each cut at the time the human took on it (MariHA's rule).
- `pilot-03` scores: one starting clip per scene, cut at three times the 95th percentile
  of the attempts that the same participant completed. `run-scene-limits` writes these
  limits. An experiment is about one participant: nothing is pooled across subjects.
- `pilot-04` scores under the same limits, from several starting clips per scene
  (`clips_per_scene`), spaced evenly over the clips of the participant by MariHA
  (`source_data/mariha/mariha/eval/spawns.py`; handbook decision 0025). A scene with fewer clips
  plays each of them once. The clips depend on the sessions that are on the machine: play
  every condition of the experiment where the same ones are. Its dataset has no remote yet.
- `pilot-05` (handbook decision 0028) plays the clips of
  `pilot-04` with three changes. An attempt ends at the first sign of a death
  (`end_on_death`, an option of MariHA), so that a fall past the exit no longer counts as
  completed. The game runs for 4 frames with no button pressed before anyone plays
  (`wait_first`), so that the first decision sees two frames. And System 2 is also called
  before that first decision (`system2_at_start`).
  Its clear rates cannot be compared with those of the earlier experiments.

The limits are computed and applied by MariHA (`source_data/mariha/mariha/eval/limits.py`), on its branch
`dev_mario_skills`. A checkout fetched before that has no such file: `invoke clean-mariha`,
then `invoke fetch-mariha`.

`pilot-03`, `pilot-04` and `pilot-05` have two controls that never look at the game (`run-blind`: no model, no cost,
five tries per clip): `human_habits` presses what the participant pressed, for as long, and
`random_right` presses random buttons that lean right. Many scenes can be cleared by luck: a
clear rate means something only next to theirs.

The clip table holds both scores of an attempt: `outcome` (cleared within the limit) and
`within_human_time` (cleared within the human's own time on that clip). MariHA's loader
skips a clip whose start state is not on the machine: a run says how many scenes it found.

## Long runs

A whole subject is days of calls (handbook decision 0019: sub-01 and sub-03, in tmux on
elm or ginkgo, one process per subject).

```bash
tmux new -s sub-01
source ~/.config/mario-skills/env                         # in each tmux session: see "Setup"
uv run invoke run-s1 --subject sub-01 2>&1 | tee -a run-s1_sub-01.log
# Ctrl-b d detaches; `tmux attach -t sub-01` comes back. A second session does sub-03.
uv run invoke run-costs --subject sub-01                   # any time, from another shell
```

- **A run is saved after every clip.** If it stops (a closed machine, Ctrl-C, an API
  that refuses for too long), the same command resumes it: clips already played are
  skipped, and a clip that was cut is played again from its start.
- **A refused call is retried** (rate limit, server error, dropped connection), with a
  wait of at most `retry: max_wait_s`. When the waits for one call add up to
  `retry: patience_s`, the run stops and says how to resume.
- **`run-costs` turns the logged tokens into dollars** with the `prices:` of
  `invoke.yaml`. Read the prices again from their source before a long run: a cost is
  valid for the prices and the date written there. It also adds up the time and CPU
  measured for each clip, and gives the peak memory.
- **To go on after a run made with `--max-clips N`, run the command without it** (or with
  a larger N). A step is skipped only when its clip table holds every clip asked for. A
  table that lacks some is stale: it is removed, with the confidence tables and the
  replay check made from the same clips, and the clips already played are kept, not paid
  for again. Only the clips are compared: changed settings need a new experiment.

## Tasks

| Task | What it does |
|---|---|
| `fetch` | `fetch-mariha` and `fetch-mario-data`, then records the inputs in `source_data/MANIFEST.json`. |
| `fetch-mariha` | Clones MariHA at the commit of `invoke.yaml`, or links a checkout (`--source`). |
| `fetch-mario-data` | Links the Mario data (`--source`). It is restricted and never downloaded. |
| `run` | `run-scene-limits`, `run-blind`, `run-s1`, `run-confidence`, `run-s1s2`, `run-costs`, then records provenance. `--force`, `--max-clips`, `--subject`, `--experiment`. |
| `run-scene-limits` | The longest attempt allowed in each scene, from the attempts the subject completed, for an experiment with `limit: scene`. Calls nothing. `--subject`, `--experiment`. |
| `run-blind` | The controls: players that never look at the game, for an experiment with `blind_tries:`. Calls nothing. Records every attempt, without a video, and saves the dataset. `--smoke`, `--subject`, `--experiment`. |
| `run-s1` | Baseline 1: System 1 alone. Records every clip in the dataset of the experiment, with its logs, and saves it. Resumes a stopped run. `--smoke`, `--max-clips`, `--subject`, `--experiment`. |
| `run-confidence` | Confidence of System 1 alone against the outcome of clips, and its quantiles. `--smoke`, `--subject`, `--experiment`. |
| `run-s1s2` | Baseline 2: System 1 with hints of System 2 on low confidence or when Mario is stuck, and at the start of each clip in `pilot-05`. Records and saves like `run-s1`. Resumes a stopped run. `--smoke`, `--max-clips`, `--subject`, `--experiment`. |
| `run-costs` | Calls, tokens, dollars, hours, CPU and peak memory by condition and model, from the clip tables and the prices of `invoke.yaml`. Calls nothing; rewritten every time. `--smoke`, `--subject`, `--experiment`. |
| `run-frame-probe` | Decisions of System 1 at several downscale factors, on frames replayed from the recordings of `run-s1`. Not part of `run`. `--smoke`, `--subject`, `--experiment`. |
| `run-hint-probe` | Whether System 1 follows a hint in words: its decisions without and with five hints, on frames replayed from the recordings of `run-s1`. Not part of `run`; calls System 1 only. `--smoke`, `--subject`, `--experiment`. |
| `run-s2-forecast` | How often each trigger would call System 2, and the dollars, from the decision log of `run-s1`. Not part of `run`; no paid call. `--smoke`, `--subject`, `--experiment`. |
| `run-replays` | Replays the recordings of one subject with `generate_replays.py` of `mario.scenes`: a video, a summary and the game variables next to each loose `.bk2`, kept on this machine; fills the events tables; saves the dataset. Not part of `run`. `--condition`, `--subject`, `--experiment`, `--jobs`. |
| `run-replay-check` | Compares each replay with the clip table (frames, death, distance) in `<condition>_replay_check.csv`. Not part of `run`. `--condition`, `--subject`, `--experiment`. |
| `create-output-dataset` | From airoh: creates the dataset of an experiment (`--name`), registers it here and creates its remotes. Safe to repeat; pushes nothing. |
| `save-output-dataset` | From airoh: saves a dataset (`--name`, `-m`, `--path` for one folder of it) and records its commit here. The runs call it themselves. |
| `push-output-dataset` | From airoh: pushes a dataset, files included, to its remotes (`--name`, `--remote`). |
| `get-output-dataset` | From airoh: restores a dataset in a fresh clone (`--name`, `--content`). |
| `run-smoke` | Every step on a made-up game with stub models, into `output_data/smoke/`. |
| `verify` | Checks that code, config, data and docs agree. Run it before committing. |
| `clean` | `clean-scene-limits`, `clean-blind`, `clean-s1`, `clean-confidence`, `clean-s1s2`, `clean-frame-probe`, `clean-hint-probe`, `clean-s2-forecast`, `clean-costs` and `clean-replay-check`, for one subject (`--subject`) in one experiment (`--experiment`, on every `clean-` task below that removes computed outputs). |
| `clean-s1` | Removes the outputs of `run-s1`: its table, and the subject's folder of `cond-s1/` in the dataset, logs included. |
| `clean-scene-limits` | Removes the output of `run-scene-limits`. |
| `clean-blind` | Removes the outputs of `run-blind`. |
| `clean-confidence` | Removes the outputs of `run-confidence`. |
| `clean-s1s2` | Removes the outputs of `run-s1s2`: its table, and the subject's folder of `cond-s1s2/` in the dataset, logs included. |
| `clean-replays` | Removes the videos, summaries and game variables of one subject; the recordings stay. `--condition`. |
| `clean-replay-check` | Removes the table of `run-replay-check`. `--condition`. |
| `clean-frame-probe` | Removes the output of `run-frame-probe`. |
| `clean-hint-probe` | Removes the outputs of `run-hint-probe`. |
| `clean-s2-forecast` | Removes the output of `run-s2-forecast`. |
| `clean-costs` | Removes the output of `run-costs`. |
| `clean-source` | `clean-mariha` and `clean-mario-data`. Never called by `clean`. |
| `clean-mariha` | Removes the MariHA checkout or link. |
| `clean-mario-data` | Removes the link to the Mario data. |

Tests: `uv run pytest`. Linter: `uv run ruff check .`.

## Data

See `source_data/CONTENT.md` for the inputs and who can get them, and
`output_data/CONTENT.md` for the tables.

## Status

The loop, the tables and the smoke test run with stub models. System 1 has answered
calls through Vertex AI (handbook run entry of 2026-12-23) and has played the clips of
one session of sub-01 in `pilot-02`, recorded one file per clip (run entries of
2026-12-29), then those of `pilot-03`, `pilot-04` and `pilot-05`. System 2 has written its first hints in
`pilot-03`, and at the start of every clip in `pilot-05`. The runs are logged in the handbook, not here.
