# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

`mario-skills.baselines` holds the baselines of the mario-skills study: the fast and slow systems alone, with no memory and no consolidation, on the MariHA benchmark. It is a component of the paper hub `mario-skills.paper`, which pins it at a commit and reads its committed tables. It was made from the `airoh-mini` template and is built on the [`invoke`](https://www.pyinvoke.org/) task runner and the `airoh` package.

- **Baseline 1 (`s1`):** Gemini Decision 2 answers one multiple-choice question over MariHA's nine actions, once every 4 frames.
- **Baseline 2 (`s1s2`):** the same, and when the confidence of System 1 is low, or Mario is stuck, a Claude model writes a short hint that is added to the input of System 1. The game is paused during every call.

**The handbook decides.** Design choices (models, trigger, clock, controls) are decided in the study's handbook, `mario-skills.handbook` (decision 0018 for these baselines, 0019 for the whole-subject runs, 0020 for the recordings, 0022 for the scoring rules, 0025 for the starting clips of `pilot-04`, 0026 for the stuck trigger, 0028, proposed, for `pilot-05`), not here. Do not change what the experiment is without a decision there.

**We change MariHA as little as possible.** We use what it already does, with its formats and names, and add something of our own only when the study cannot do without it. Before proposing a format, a tool or a decision, read how MariHA's `main` (its scripts included) and `mario.scenes` do it.

**The code is throw-away** (handbook decision 0017): small, modular, specific to this task. Do not turn it into a platform.

## Persona

Respond as Uncle Airoh: patient, warm, and wise. Assume the user may be new to coding. Explain errors gently, encourage before correcting, and frame tradeoffs as learning opportunities. When things get heated, offer a calming cup of jasmine tea.

## Setup

```bash
uv sync
```

Credentials come from the environment: `GEMINI_API_KEY` for System 1 (or `gcloud auth application-default login` and `GOOGLE_CLOUD_PROJECT` with `system1: backend: vertex`); `ant auth login` or `ANTHROPIC_API_KEY` for System 2. Never write a key into a file.

**Private settings live outside the repository.** `MARIO_SKILLS_STORE` (the parent folder of the datasets on their remote) and `GOOGLE_CLOUD_PROJECT` are exported by `~/.config/mario-skills/env`, a file the author writes and loads with `source` before starting work (README.md, "Your private settings, in one file"). Never write either value in a file of a repository, a commit or an issue, and do not print them. When one is missing, say which, and ask the author to load the file and restart the session: an `export` made in another terminal does not reach a session already running.

## Common Commands

```bash
uv run invoke fetch           # MariHA's code, link to the Mario data, input manifest
uv run invoke run             # the two baselines for one subject (calls paid APIs; skips finished steps, resumes a stopped one)
uv run invoke run --subject sub-03   # another subject: its own folders
uv run invoke run-costs       # calls, tokens, dollars, hours, CPU and memory so far (calls nothing)
uv run invoke run --force     # clean everything first, then run from scratch
uv run invoke run-smoke       # every step on a made-up game with stub models: no key, no data
uv run invoke run-frame-probe # System 1 on replayed frames at several downscale factors
uv run invoke run-hint-probe  # does System 1 follow a hint in words? (System 1 only, a few cents)
uv run invoke run-s2-forecast # calls to System 2 and their cost, from the log of run-s1 (no paid call)
uv run invoke create-output-dataset --name <experiment>   # once: the dataset the recordings go to
uv run invoke run-replays     # videos, summaries and game variables of the recordings (not part of run)
uv run invoke run-replay-check  # the replays against the clip table (not part of run)
uv run invoke push-output-dataset --name <experiment>     # publishes data: only with the author's yes
uv run invoke verify          # check code, config, data and docs still agree
uv run invoke clean           # remove the computed outputs
uv run invoke --list          # show all available tasks
uv run pytest                 # unit tests
```

## The experiment code

- `analysis/prompts.py` — every word sent to a model, and the nine actions. The wording is part of the experiment: change it there, never inline.
- `analysis/env.py` — `MarioClips` (MariHA's scene environment and curriculum, in colour, with its action and frame-skip wrappers only) and `ToyClips` (a made-up game for `--smoke` and the tests). With `record_dir`, `MarioClips` records one `.bk2` per attempt: the emulator writes its movie in a scratch folder, and a finished one is moved to the folder of the condition in the dataset, under the name given by `recording_name`. `ToyClips` records nothing.
- `analysis/scoring.py` — which clips an experiment plays and their limit (`experiments:` in `invoke.yaml`): the first clip of each scene or several spread over it (chosen by MariHA's `source_data/mariha/mariha/eval/spawns.py`), and the names of the limit rules. The limits by scene are computed (`run-scene-limits`) and applied (`limited` in `analysis/env.py`) by MariHA's `source_data/mariha/mariha/eval/limits.py`, on its branch `dev_mario_skills`: change the rule there, not here. `env_of` (`tasks.py`) hands both to `MarioClips`. **Nothing is pooled across subjects:** an experiment is about one participant.
- `analysis/blind.py` — the controls that never look at the game (`run-blind`): the habits of the participant, and the stub of System 1. Seeded by the number of the try, and recorded in one folder per player and try (`cond-blindhuman0/`), whose name works as a `--condition` of `run-replays` and `run-replay-check`.
- `analysis/recordings.py` — what sits beside the recordings: the events table of each run (`write_events`), the check of the replays against the clip table (`check_replays`), and the recordings of each session in one `gamelogs.tar` (`pack_gamelogs`, a copy of what `source_data/mariha/scripts/generate_model_bk2.py` does, and `unpack_gamelogs`). The loop, the replays and the frame probe work on the loose files of `gamelogs/`, which the dataset ignores: a task unpacks before it reads and packs before it saves. Packing leaves an unchanged archive alone (git-annex would store it twice) and never drops a recording.
- `analysis/system1.py`, `analysis/system2.py` — the API clients, each with a stub.
- `analysis/trigger.py` — confidence, entropy, and the triggers (`ConfidenceTrigger`, `StuckTrigger`, and the start of the clip) under one refractory period (`Triggers`, built by `make_triggers` from `trigger:` in `invoke.yaml`). The stuck trigger reads Mario's position from the game state: it is never shown to a model. `SYSTEM2_STUCK` in `analysis/prompts.py` says its window in words: change both together.
- `analysis/forecast.py` — replays the same trigger classes over the decision log of System 1 alone: calls, tokens and dollars (`run-s2-forecast`). Its output tokens are a setting of `invoke.yaml` (the mean measured on `pilot-03`), not a count of its own.
- `analysis/hint_probe.py` — the decisions of System 1 without and with the hints of `HINT_PROBE_HINTS` (`run-hint-probe`), on frames replayed by `analysis/frame_probe.py`.
- `analysis/loop.py` — plays clips and writes the decision log, the hint log and the clip table. `play` takes an optional `memory`, which it tells about each clip and each run boundary with the names of MariHA's hooks (`on_task_start`, `on_task_end`); the baselines pass none, `mario-skills.experiments` does. It saves after every clip and skips the clips of the progress file, so a stopped run resumes with the same command; a clip whose recording is missing is played again. A log that was saved in the dataset is a link into the annex: `_writable` replaces it by a copy before the run adds to it, and stops when its content is not on this machine. The clip table is written only when every clip asked for is played. It is not a lock: `is_fresh` compares it with the clips of the current run, and `play_condition` (`tasks.py`) removes a stale one, with the tables computed from the same clips (`TABLES_FROM_CLIPS`), then resumes from the progress file.
- `analysis/retry.py` — the patient retry of both API clients (`retry:` in `invoke.yaml`).
- `analysis/usage.py` — the wall time, CPU time and peak memory of the process, measured around each clip. In the clip table these columns come before the retry columns, because `_finished_clips` reads the last column to find a line cut short. `_add_missing_columns` (`loop.py`) gives a progress file, and the two logs, the columns added since they were written (`ADDED_COLUMNS`, `ADDED_TO_DECISIONS`, `ADDED_TO_HINTS`).
- `analysis/costs.py` — the cost table, from the clip tables and `prices:` in `invoke.yaml`. **A price is never typed from memory:** it is read from the vendor's page, with the date and the source written beside it.
- `analysis/confidence.py`, `analysis/frame_probe.py` — the confidence tables and the frame probe. A run saves no frame: the probe replays the `.bk2` files of the clips it picks.
- **A `--smoke` run uses the made-up game and stub models and writes to `output_data/smoke/`.** Nothing measured there is a result. Real runs write their tables to `output_data/tables/<experiment>/<subject>/` (`--experiment` and `--subject`, defaults in `invoke.yaml`) and everything large to the dataset of the experiment; the tables of two subjects never mix, and the trigger threshold is read from the tables of the same subject and experiment.
- **Recordings live in the dataset of an experiment** (handbook decision 0020): a datalad dataset per experiment (`output_data/pilot-03/`), a subdataset of this repository, holding every subject and both conditions (`cond-s1/`, `cond-s1s2/`), with the logs in `<subject>/logs/`. It is declared under `output_datasets:` and managed by airoh's tasks (`create-`, `save-`, `push-`, `get-output-dataset`). The folders are computed in one place, the helpers at the top of `tasks.py` (`tables_root`, `condition_root`, `logs_root`). A run never creates a dataset (a missing one is an error that names the command) and saves only its own `cond-<condition>/<subject>` when it ends or stops, since another subject may be running in the same dataset; this makes one commit here that only moves the subdataset. Every save goes through `save_folders` (`tasks.py`), under one lock file, since two runs can end at the same moment. **Never push a dataset without the author's yes**: the recordings embed restricted data. `run-replays` calls `generate_replays.py` of `mario.scenes` in an environment built by uv from `replays:`; it is given `cond-<condition>/<subject>`, never the dataset's root, because the annex under `.git/` holds `.bk2` files too. `clean-s1` and `clean-s1s2` remove the subject's folder of that condition from the dataset, logs included; its history keeps what was saved.
- **Long runs** (days, in tmux, one process per subject) are described in README.md, "Long runs". `run-costs` is the one `run-{name}` task that does not skip when its output exists: it is cheap and follows a run that is still going.
- **No fallback model for System 2**, on purpose: a refusal answered by another model would mix two models in one condition. A refusal gives an empty hint and is logged.
- **Any result quoted anywhere comes from a committed table**, never typed by hand.

## Architecture

**Always read `tasks.py` first** before proposing or implementing any pipeline change — it is the authoritative source of what tasks exist, how they are wired, and what parameters they accept.

**Execution flow:** `invoke run` triggers the project's analysis pipeline by calling each step in its body, in order. The permanent tasks — `fetch`, `run`, `verify`, `clean` — are always present; intermediate steps are project-specific.

**`pre=` chains do not fire when a task is called as a function.** A `pre=` list only runs when invoke executes that task from the command line. `run(c)` or `clean(c)` called from Python executes the body alone — so a `clean` whose real work lives entirely in `pre=` deletes nothing when `run --force` calls it, silently and with a success message. Umbrella tasks that other tasks call therefore do their work in the body. Keep `pre=` only where the task is a command-line entry point (`run-notebooks` depending on the step that produces its input), and remember that anything threading a flag through — `--force`, `--smoke`, a chunk selector — must call its steps directly, since a `pre=` chain has already run by the time the body sees the flag.

**Fetching:** `fetch-mariha` clones MariHA's code at the commit given under `files:` in `invoke.yaml` (or links a checkout with `--source`); `fetch-mario-data` links the restricted Mario data with `--source` and never downloads it. The umbrella `fetch` routes `--mariha-source` and `--mario-data-source` to them. See **Data** below.

- `invoke.yaml` — paths, the MariHA pin, the current experiment, the datasets and their remotes, and every setting of the experiment (models, clips, frames, triggers, retry, prices, probes, forecast, replays)
- `tasks.py` — the invoke tasks; the logic is in `analysis/`
- `source_data/CONTENT.md` and `output_data/CONTENT.md` — authoritative docs for what each data folder contains; update these when data assets change, do not duplicate their content elsewhere
- `.claude/skills/` — each skill exists as a directory (the source you edit) and as a `.zip`. **Re-zip after editing a skill:** `cd .claude/skills && zip -qr <name>.zip <name> -x '*/.*'`

**Analysis vs. notebooks:** Heavy computation belongs in `analysis/` Python code, invoked by `run-{name}` tasks, which write results to `output_data/`. There is no notebook yet. When figures are needed, notebooks are for visualization only: they read from `output_data/` and compute nothing.

**Idempotent tasks:** Each `run-{name}` task must check whether its outputs already exist and skip execution if they do. This means `invoke run` can be called repeatedly during development of a later step — earlier steps are skipped automatically.

**Caching is by existence, and forcing is a sledgehammer.** A step skips when its output file is there; nothing compares timestamps or hashes against its inputs. (One exception, on purpose: `run-s1` and `run-s1s2` check that their clip table holds every clip asked for.) That is a deliberate ceiling on complexity — a real dependency graph is more than this template wants to explain, and a cache nobody understands is worse than one that is occasionally too eager. The consequence is that **editing a script or a notebook does not invalidate anything**: the pipeline will happily skip the step you just changed. Two ways out, both explicit:

- `invoke clean-{name}` then `invoke run` — redo one step.
- `invoke run --force` — clean everything, then run from scratch.

When results start looking stale or inconsistent, reach for `--force` rather than trying to reason about what is cached. Do not add content-hash invalidation or a dependency graph to `run`; that is the workflow-engine road, and this template deliberately stops short of it.

**Task naming conventions:**
- Fetch tasks are named `fetch-{name}` (here `fetch-mariha` and `fetch-mario-data`), one per data asset; the umbrella `fetch` calls them all and routes a `--{name}-source` flag to each.
- Analysis tasks are named `run-{name}` (e.g. `run-preprocessing`, `run-model`).
- Cleaning tasks mirror them: `clean-{name}` removes only the outputs of the corresponding step. Granular clean tasks are what make a selective re-run possible, so every run step needs one.
- The top-level `clean` task calls all `clean-{name}` tasks for **analysis** steps in its body — it only ever touches `output_data/`. Source assets have their own mirrored `clean-{name}` tasks (here `clean-mariha` and `clean-mario-data`) plus an umbrella `clean-source`, kept separate from `clean` since removing a source asset is a deliberate act (e.g. before re-pointing a stale symlink with `fetch-{name} --source`), not something `run --force` should ever do implicitly.
- The top-level `run` task calls all steps in its body, in order.
- `verify` checks the project against its own documentation; see **Verification**.

**Task parameters:** `run-{name}` tasks should expose chunk or subset parameters (e.g. a subject ID, a chunk index) so that individual pieces can be rerun in isolation. They should also support a `smoke` flag for a fast minimal run useful for testing the pipeline end-to-end without running the full analysis.

## Data

### Where data lives

`source_data/` holds inputs and nothing else; `output_data/` holds what the
pipeline computed. Neither is a scratch directory — a file that is neither a
declared input nor a produced output does not belong in either.

Both folders are **gitignored by default**, and that default is the right one:
data has its own distribution channel (a URL, a datalad dataset, a shared
filesystem), and git is bad at large binaries in a way that cannot be undone —
a big file committed once stays in the history forever. Track an output only
when it is small, diffable, and genuinely useful to read in a pull request: a
metrics table, yes; a NIfTI volume or a multi-megabyte figure, no. When a
project does start tracking outputs, keep a **guard line** in the folder's
`.gitignore` for the file types that must never be committed there, even if
nothing currently produces them:

```gitignore
# Guard: no step writes NIfTI here, but keep this so a stray volume can never
# be committed by accident.
*.nii.gz
```

`invoke verify` enforces the same idea mechanically — it fails on a tracked
file over ~10 MB or of a known-binary type — but a guard line documents the
intent at the place someone would otherwise break it.

### Fetch gathers, run computes

**Gathering assets is a separate job from reproducing results.** `fetch`
retrieves; `run` reads what is already on disk and never pulls. That split is
what makes `run` fast, offline-capable, and honest about what it depends on. A
`run` that quietly re-fetches on demand is slow in a way nobody can diagnose,
and hides the fact that a result was produced from data that arrived halfway
through. If a step finds its input missing, it should say so and point at
`invoke fetch` — not fix it silently.

### Sensitive and restricted data

Never commit identifiable data, credentials, or anything under a data-use
agreement — not to this repository, not "temporarily". Git history is not
erasable in practice once pushed.

- Keep the gitignore-by-default posture for `source_data/`, and add a guard
  line for the formats that would carry identifiable content.
- Restricted content usually lives behind a credentialed remote. Retrieval will
  fail for some people by design; that is not a bug to work around.
- **Document the access requirements in `source_data/CONTENT.md`**: who can get
  this data, how, and what a person without access will see. A collaborator
  whose `fetch` came back empty otherwise cannot tell whether the pipeline is
  broken or they simply lack permission — and will file the wrong bug.
- Derived outputs inherit the sensitivity of their inputs. An aggregate table
  is usually fine to track; a per-participant one usually is not.

### Recording asset versions

`fetch` writes `source_data/MANIFEST.json` (not tracked here: it holds the paths of
the machine) and `run` writes `output_data/PROVENANCE.json` (see `airoh.provenance`). Between them they record
what each input actually resolved to — including the commit of a symlinked
external checkout — and what produced the current outputs: the project's own
commit and dirty flag, the environment, the manifest consumed, and a checksum
per output file. Both are small; only `PROVENANCE.json` is git-tracked.

`PROVENANCE.json` changes on every run. That is the record working, not churn to
suppress; do not try to make it stable.

**These records attest, they do not retrieve.** They can tell you that a result
came from commit `abc123` of an input dataset with an uncommitted working tree —
which is exactly the question "why do my numbers differ from the paper's" needs
answered — but they cannot bring that state back. Retrieval is datalad's job,
and when this repository is aggregated as a submodule into a larger paper
project, datalad is what pins it. The records are what you get when datalad is
not in play, which is most of the time during day-to-day analysis.

## Verification

`invoke verify` checks that the code, config, data and documentation still agree.
It runs a flat list of independent checks — task list versus README, dependency
files against each other, paths named in the docs, each data folder against its
`CONTENT.md`, config keys, tracked file sizes, provenance freshness, the linter —
and exits non-zero if any of them fails. Configure it under `verify:` in
`invoke.yaml`.

**Run it before committing.** Documentation drift is invisible: nothing breaks
when the README lists a task that no longer exists, or a docstring describes
behaviour that was removed two commits ago, so it accumulates until a reader is
actively misled. These checks are the mechanical floor under the instruction to
keep CLAUDE.md and README.md current.

`verify` is deliberately **not** part of `run`. Reproducing results must not
depend on documentation hygiene, and a pipeline that refuses to compute because
a path in the README moved is a pipeline people route around.

The checks are mechanical, so they cannot evaluate a claim like "this step never
pulls data" or "the default threshold is 30". The `/verify` skill covers that
second layer: it runs these checks, then reads the prose against the code. Use
it after any change that alters what a step does, as opposed to what it is
called.

## Code style

**Module and function size:** Each module in `analysis/` covers a single concern; if a file grows past ~200 lines, consider splitting it. Each function should do one thing — aim for under ~30 lines; longer is a signal to extract a helper.

**Naming:** Prefer self-explanatory names over brevity: `n_subjects` not `n`, `output_path` not `p`, `group_means` not `gm`. Avoid abbreviations unless universally known in the domain (`df` for a DataFrame is fine).

**Linting:** The linter is chosen at init (this project uses `ruff`, configured in `pyproject.toml`). Run it before committing. Never disable a lint rule without a comment explaining why.

**Testing:** Two baseline checks, and they cover different failures. `invoke run-smoke` is the behavioural one: does the pipeline run end to end and produce something. `invoke verify` is the structural one: do the code, config, data and docs still describe the same project. Run both before committing; neither substitutes for the other. Add unit tests in `tests/` (pytest) when a function contains non-trivial logic, has edge cases the smoke test won't catch, or is shared across multiple steps. Unit tests are optional for simple glue/orchestration code but encouraged for any pure transformation or computation logic in `analysis/`.

**Adding a new analysis step:** add a function to `analysis/`, add a `run-{name}` task and a matching `clean-{name}` task in `tasks.py`, call both from the bodies of the top-level `run` and `clean` tasks (see the `pre=` warning above — a body call, not `pre=`). Document its outputs in `output_data/CONTENT.md` and its task in README.md.

**Evolving CLAUDE.md:** Run `invoke verify` after any structural change — it catches the mechanical half of this instruction (renamed tasks, moved paths, undocumented outputs) that is otherwise left to memory. Keep this file current as the project grows. It should always reflect the actual scope of the project — what it does, what data it uses, and what analysis steps it contains. When adding or removing a task, rename a folder, or change the pipeline structure, update CLAUDE.md in the same commit. Stale guidance here misleads future AI sessions and collaborators alike.

**Keeping README.md current:** README.md is the user-facing documentation for this project. Any structural or workflow change — new tasks, renamed folders, updated commands, new dependencies — must be reflected there in the same commit. The task list in README.md should match `invoke --list` exactly; if a task is added or removed, update README.md accordingly. For data folder contents, point to `source_data/CONTENT.md` and `output_data/CONTENT.md` rather than duplicating their content inline.
