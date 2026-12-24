# Output Data

Written by `invoke run` (and by `invoke run-frame-probe`), **one folder per subject**:
`sub-01/`, `sub-03/`, and so on (`--subject`, default `subject` in `invoke.yaml`). The
tables at the top of each subject folder are small and **tracked in git**: the paper hub
reads them from a clone it never runs.

In each `<subject>/`:

- `s1_clips.csv` — baseline 1, System 1 alone: one row per clip, with the outcome
  (`completed`, `died` or `timeout`), the number of decisions, the distance travelled,
  the mean confidence, the calls, tokens and latency of each system, and the refused
  calls and seconds waited (`s1_retries`, `s1_waited_s`, `s2_retries`, `s2_waited_s`).
  It exists only when every clip is played. Written by `run-s1`.
- `s1_confidence_by_outcome.csv` — confidence and entropy of System 1 alone, by clip
  outcome and by number of decisions before the end of the clip. Written by
  `run-confidence`.
- `s1_confidence_quantiles.csv` — quantiles of the confidence of System 1 alone. The
  trigger threshold of baseline 2 for the same subject is read here. Written by
  `run-confidence`.
- `s1s2_clips.csv` — baseline 2, System 1 with hints of System 2: the same columns as
  `s1_clips.csv`; `s2_calls` and the `s2_` columns count the calls to System 2. Written
  by `run-s1s2`.
- `costs.csv` — what the runs cost: one row per condition and model, with the clips
  played, the calls, the input and output tokens, the prices used (dollars per million
  tokens, from `prices:` in `invoke.yaml`), the dollars, the hours of API latency, the
  hours waited on refused calls, and `finished` (false while the condition is still
  running: the row then counts the clips played so far). Written by `run-costs`, and
  rewritten at every call.
- `frame_probe.csv` — decisions of System 1 on saved frames at several downscale
  factors, compared with the first factor. Written by `run-frame-probe`.

At the top of `output_data/`:

- `PROVENANCE.json` — the commit, environment, inputs and output checksums of the last
  `invoke run`, whichever subject it was for.

Not tracked:

- `<subject>/logs/` — one row per decision (`s1_decisions.csv`, `s1s2_decisions.csv`),
  one row per hint (`s1_hints.csv`, `s1s2_hints.csv`, with the text of each hint), one
  row per clip played so far (`s1_clips_progress.csv`, `s1s2_clips_progress.csv`: what a
  stopped run resumes from), and `frames/`, the frames saved for the probe.
- `smoke/` — the same layout as a subject folder, written by `--smoke` runs with a
  made-up game and stub models. **Never a result.**
