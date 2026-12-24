# mario-skills baselines

The slow and fast systems alone, with no memory and no consolidation: the baselines of
the [mario-skills](https://github.com/mario-skills) study, on the
[MariHA](https://github.com/courtois-neuromod/MariHA) benchmark. The design is decided
in the study's handbook (decision 0018), not here.

Two baselines play the same clips of human play, one decision every 4 frames:

1. **System 1 alone.** Gemini Decision 2 answers one multiple-choice question whose
   options are MariHA's nine actions, and the most probable action is played.
2. **System 1 with System 2.** The same, and when the confidence of System 1 is low a
   Claude model looks at the recent frames and writes a short hint in words, which is
   added to the input of System 1. The game is paused during every call.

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

## Use

```bash
uv run invoke run-smoke                                  # no key, no data, no cost
uv run invoke fetch --mario-data-source /path/to/data    # MariHA's code, link to the data
uv run invoke run --max-clips 5                          # a first look: calls both APIs
uv run invoke run --subject sub-03                       # every clip of one subject
uv run invoke run-costs --subject sub-03                 # what it cost so far
```

Each subject has its own folder, `output_data/<subject>/`; `--subject` defaults to
`subject` in `invoke.yaml`.

`invoke run` calls paid APIs. Every step is skipped when its output exists: after
editing code or `invoke.yaml`, use `invoke clean-{name}` for one step or
`invoke run --force` for all of them.

The models, the clips, the frames sent, the trigger, the retry, the prices and the frame
probe are set in `invoke.yaml`. Every word sent to a model is in `analysis/prompts.py`.

## Long runs

A whole subject is days of calls (handbook decision 0019: sub-01 and sub-03, in tmux on
elm or ginkgo, one process per subject).

```bash
tmux new -s sub-01
export GOOGLE_CLOUD_PROJECT=<your Google Cloud project>   # never written in a file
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
  valid for the prices and the date written there.
- After `--max-clips N`, the same command without it continues from clip N.

## Tasks

| Task | What it does |
|---|---|
| `fetch` | `fetch-mariha` and `fetch-mario-data`, then records the inputs in `source_data/MANIFEST.json`. |
| `fetch-mariha` | Clones MariHA at the commit of `invoke.yaml`, or links a checkout (`--source`). |
| `fetch-mario-data` | Links the Mario data (`--source`). It is restricted and never downloaded. |
| `run` | `run-s1`, `run-confidence`, `run-s1s2`, `run-costs`, then records provenance. `--force`, `--max-clips`, `--subject`. |
| `run-s1` | Baseline 1: System 1 alone. Resumes a stopped run. `--smoke`, `--max-clips`, `--subject`. |
| `run-confidence` | Confidence of System 1 alone against the outcome of clips, and its quantiles. `--smoke`, `--subject`. |
| `run-s1s2` | Baseline 2: System 1 with hints of System 2 on low confidence. Resumes a stopped run. `--smoke`, `--max-clips`, `--subject`. |
| `run-costs` | Calls, tokens, dollars and hours by condition and model, from the clip tables and the prices of `invoke.yaml`. Calls nothing; rewritten every time. `--smoke`, `--subject`. |
| `run-frame-probe` | Decisions of System 1 on saved frames at several downscale factors. Not part of `run`. `--smoke`, `--subject`. |
| `run-smoke` | Every step on a made-up game with stub models, into `output_data/smoke/`. |
| `verify` | Checks that code, config, data and docs agree. Run it before committing. |
| `clean` | `clean-s1`, `clean-confidence`, `clean-s1s2`, `clean-frame-probe` and `clean-costs`, for one subject (`--subject`). |
| `clean-s1` | Removes the outputs of `run-s1`. |
| `clean-confidence` | Removes the outputs of `run-confidence`. |
| `clean-s1s2` | Removes the outputs of `run-s1s2`. |
| `clean-frame-probe` | Removes the output of `run-frame-probe`. |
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
calls through Vertex AI (handbook run entry of 2026-12-23). **The real game has not been
played and System 2 has not been called**: the Claude client and the MariHA environment
adapter are written from the documentation and the code of each, and are untested. The
runs are logged in the handbook, not here.
