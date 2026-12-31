# Output Data

Written by `invoke run` (and by the `run-` tasks that are not part of it). Two places
per experiment (`--experiment`, default `experiment` in `invoke.yaml`; handbook decision
0020): small tables, tracked here, and a dataset for everything large.

## `tables/<experiment>/<subject>/`

For example `tables/pilot-02/sub-01/`. Small and **tracked in git**: the paper hub reads
these tables from a clone it never runs.

- `s1_clips.csv` — baseline 1, System 1 alone: one row per clip, with the outcome
  (`completed`, `died` or `timeout`), the number of decisions, the number of game
  frames played (`frames`), the distance travelled (`x_traveled`: Mario's position at
  the end minus his position after the first decision), the mean confidence, the calls,
  tokens and latency of each system, what the process used (below), and the refused
  calls and seconds waited (`s1_retries`, `s1_waited_s`, `s2_retries`, `s2_waited_s`).
  `human_frames` is what the human took on that clip, `frame_limit` the longest attempt
  allowed, and `within_human_time` whether the agent completed the scene in no more
  frames than the human took, whatever the human's outcome. `death_kind` is `pit` or
  `enemy` for a death in an experiment that ends attempts there (`end_on_death`), and is
  empty otherwise.
  `wall_s` is the duration of the clip, waits for the API included; `cpu_s` is the CPU
  time of the process, emulator included and all threads added up; `peak_rss_mb` is
  the peak memory of the process since it started, not of that clip alone. These six
  are empty for a clip played before they were measured, and absent from a table
  finished before then. The table exists only when every clip asked for is played; a later run that asks for more clips removes it, and writes
  it again at its end. Written by `run-s1`.
- `s1_confidence_by_outcome.csv` — confidence and entropy of System 1 alone, by clip
  outcome and by number of decisions before the end of the clip. Written by
  `run-confidence`.
- `s1_confidence_quantiles.csv` — quantiles of the confidence of System 1 alone. The
  trigger threshold of baseline 2 for the same subject and experiment is read here.
  Written by `run-confidence`.
- `s1s2_clips.csv` — baseline 2, System 1 with hints of System 2: the same columns as
  `s1_clips.csv`; `s2_calls` and the `s2_` columns count the calls to System 2. Written
  by `run-s1s2`.
- `costs.csv` — what the runs cost: one row per condition and model, with the clips
  played, the calls, the input and output tokens, the prices used (dollars per million
  tokens, from `prices:` in `invoke.yaml`), the dollars, the hours of API latency, the
  hours waited on refused calls, the hours, CPU hours and peak memory of the process
  that played the clips (`wall_hours`, `cpu_hours`, `peak_rss_mb`: on the row of
  System 1 only, since one process runs both systems; over the measured clips only, and
  empty when there are none; replays are not counted), and `finished` (false while the
  condition is still running: the row then counts the clips played so far). Written by `run-costs`, and
  rewritten at every call.
- `frame_probe.csv` — decisions of System 1, at several downscale factors, on frames replayed
  from the recordings of `run-s1`, compared with the first factor. Written by `run-frame-probe`.
- `hint_probe.csv` — decisions of System 1 without and with a hint, on what it saw at some
  moments of the clips of `run-s1`: one row per moment and hint, with the action the hint
  asks for (`target`, empty for a text that asks for none), the probability of that action
  without and with the hint, the winning action of each, and how far the probabilities
  moved (`total_variation`, from 0 to 1). The call without a hint is made once per moment
  and repeated on its rows. Written by `run-hint-probe`.
- `hint_probe_summary.csv` — the same, one row per hint: means, and the shares of moments
  where the target rises, where it wins, and where the winning action changes. Written by
  `run-hint-probe`.
- `s2_forecast.csv` — how often System 2 would have been called on the decisions of
  System 1 alone: for each trigger alone and for both, one row per clip outcome and a total
  (`all`), with the calls, the clips with a call and the calls per decision. The dollars are
  those the hints add (`s2_dollars`, and `s1_dollars` for the second decision of System 1 at
  each hint). `s2_input_tokens_per_call` is counted by the API on a few real requests;
  `s2_output_tokens_per_call_assumed` is a setting of `invoke.yaml`, not counted on these calls. Written by
  `run-s2-forecast`.
- `s1_replay_check.csv`, `s1s2_replay_check.csv`, and one per blind try that was
  replayed (`blindhuman0_replay_check.csv`) — one row per clip: the clip table
  against the replay of the clip's recording. `replayed` (a replay exists),
  `frames_agree` (the replay has as many frames as were played), `died_agrees` (a life
  is lost in the replay exactly when the outcome is `died`; empty for a death that ended the
  attempt at once, `end_on_death`), and `x_difference`, the
  distance of the replay (`replay_x_traveled`, from the scroll registers) minus
  `x_traveled`: the two are not the same measure. Written by `run-replay-check`.

- `scene_limits.csv` — for an experiment whose limit is set by scene (`pilot-03`, `pilot-04`, `pilot-05`): one row
  per scene, with the number of attempts the participant completed, their median, quantile
  and slowest durations in game frames (60 per second), the `quantile` and `multiplier`
  used, and `limit_frames`, the longest attempt allowed. Written by `run-scene-limits`.
- `blind_clips.csv` — the controls that never look at the game: one row per `player`
  (`human_habits` or `random_right`), `try` and clip, with the columns of `s1_clips.csv`
  that describe the play. The recordings are in the dataset, one folder per player and
  try: `cond-blindhuman0/`, `cond-blindrandom0/` and so on. Written by `run-blind`.
- `human_habits.csv` — how many times the participant went from one action (`after`, a
  row) to another (a column), one decision (4 frames) apart; the row `start` counts the
  first action of each clip. Written by `run-blind`.

## `<experiment>/`: the dataset of an experiment

Each experiment (`pilot-02/`, `pilot-03/`, `pilot-04/`, `pilot-05/`) is a datalad dataset, registered here as a subdataset. This repository
records its commit and carries none of its files; they are pushed to the remotes named
under `output_datasets:` in `invoke.yaml`, and restored in a fresh clone with
`invoke get-output-dataset --name pilot-03` (the address of the remote is read from the
environment variable `MARIO_SKILLS_STORE`). An experiment is one set of settings, for
every subject and both conditions. Each condition has its folder, `cond-s1/` and
`cond-s1s2/`, a tree with the names of `mario.scenes` and a `run` entity in the names of
the clips:

- `<subject>/<session>/gamelogs.tar` — the recordings of the session, in an uncompressed
  archive like those of MariHA and `mario.scenes`. Its members are
  `gamelogs/<subject>_<session>_task-mario_run-NN_level-L_scene-S_clip-<code>.bk2`: one recording per attempt of the agent: the buttons, and the state of the game
  at the start of the human clip. Written by `run-s1`, `run-s1s2` and `run-blind`. **It embeds
  restricted data** (the start state is cut from a human recording): the datasets
  are shared like the Mario data, never made public.
- `<subject>/<session>/gamelogs/` — the same recordings, loose: on this machine only,
  ignored by the dataset. The tasks unpack the archive there when a recording is missing.
- `..._recording.mp4`, `..._summary.json`, `..._variables.json`, next to each loose
  recording, so on this machine only — the video of the attempt, its summary (frames, score, lives lost,
  distance) and the game variables of every frame. Written by `run-replays`.
- `<subject>/<session>/func/<subject>_<session>_task-mario_run-NN_desc-scenes_events.tsv`
  — the rows of the human table of `mario.scenes` for the clips the agent played.
  `onset`, `frame_start`, `phase`, `rep_index` and `level` are the human's (the
  agent starts where the human did); `stim_file`, `outcome`, `duration` and
  `frame_stop` are the agent's; `human_outcome` is added; the gameplay columns
  (`ScoreGained` to `X_Traveled`) come from the replay and are `n/a` before
  `run-replays`. Written by `run-s1`, `run-s1s2` and `run-blind`, and again by `run-replays`.
- `<subject>/logs/` — one row per decision (`s1_decisions.csv`, `s1s2_decisions.csv`),
  one row per hint (`s1_hints.csv`, `s1s2_hints.csv`, with the text of each hint; `trigger` says what
  called, `start`, `confidence`, `stuck` or `both`, in the hints and in the decisions, and is empty
  in the rows written before the stuck trigger; `tool_calls` is empty for the baselines, whose
  System 2 has no tools), one
  row per clip played so far (`s1_clips_progress.csv`, `s1s2_clips_progress.csv`: what a
  stopped run resumes from). The blind players leave no log.

`pilot-02/` was recorded before the recordings were packed. Its `.bk2` files, and the
replays of two of them, are saved one by one in `gamelogs/`, and `logs/frames/` holds the
frames that a run used to save. A task run on it now would add an archive beside them.

## The rest

- `PROVENANCE.json` — the commit, environment, inputs and output checksums of the last
  `invoke run`, whichever subject and experiment it was for. Tracked.
- `smoke/` — the tables and a `logs/` folder, written by `--smoke` runs with a made-up
  game and stub models. Not tracked. **Never a result.**
