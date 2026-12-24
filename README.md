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
  The Vertex route answered on 2026-12-23, then met a low rate limit.
- System 2: `ant auth login`, or `ANTHROPIC_API_KEY`
  ([ant CLI](https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart)).

## Use

```bash
uv run invoke run-smoke                                  # no key, no data, no cost
uv run invoke fetch --mario-data-source /path/to/data    # MariHA's code, link to the data
uv run invoke run --max-clips 5                          # a first look: calls both APIs
uv run invoke run                                        # the clips set in invoke.yaml
```

`invoke run` calls paid APIs. Every step is skipped when its output exists: after
editing code or `invoke.yaml`, use `invoke clean-{name}` for one step or
`invoke run --force` for all of them.

The models, the clips, the frames sent, the trigger and the frame probe are set in
`invoke.yaml`. Every word sent to a model is in `analysis/prompts.py`.

## Tasks

| Task | What it does |
|---|---|
| `fetch` | `fetch-mariha` and `fetch-mario-data`, then records the inputs in `source_data/MANIFEST.json`. |
| `fetch-mariha` | Clones MariHA at the commit of `invoke.yaml`, or links a checkout (`--source`). |
| `fetch-mario-data` | Links the Mario data (`--source`). It is restricted and never downloaded. |
| `run` | `run-s1`, `run-confidence`, `run-s1s2`, then records provenance. `--force`, `--max-clips`. |
| `run-s1` | Baseline 1: System 1 alone. `--smoke`, `--max-clips`. |
| `run-confidence` | Confidence of System 1 alone against the outcome of clips, and its quantiles. `--smoke`. |
| `run-s1s2` | Baseline 2: System 1 with hints of System 2 on low confidence. `--smoke`, `--max-clips`. |
| `run-frame-probe` | Decisions of System 1 on saved frames at several downscale factors. Not part of `run`. `--smoke`. |
| `run-smoke` | Every step on a made-up game with stub models, into `output_data/smoke/`. |
| `verify` | Checks that code, config, data and docs agree. Run it before committing. |
| `clean` | `clean-s1`, `clean-confidence`, `clean-s1s2` and `clean-frame-probe`. |
| `clean-s1` | Removes the outputs of `run-s1`. |
| `clean-confidence` | Removes the outputs of `run-confidence`. |
| `clean-s1s2` | Removes the outputs of `run-s1s2`. |
| `clean-frame-probe` | Removes the output of `run-frame-probe`. |
| `clean-source` | `clean-mariha` and `clean-mario-data`. Never called by `clean`. |
| `clean-mariha` | Removes the MariHA checkout or link. |
| `clean-mario-data` | Removes the link to the Mario data. |

Tests: `uv run pytest`. Linter: `uv run ruff check .`.

## Data

See `source_data/CONTENT.md` for the inputs and who can get them, and
`output_data/CONTENT.md` for the tables.

## Status

The loop, the tables and the smoke test run with stub models. As of the first commit of
this code, **nothing has been run against Gemini Decision 2, a Claude model or the real
game**: the two API clients and the MariHA environment adapter are written from the
documentation and the code of each, and are untested.
