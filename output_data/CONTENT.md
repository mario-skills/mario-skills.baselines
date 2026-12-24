# Output Data

Written by `invoke run` (and by `invoke run-frame-probe`). The tables at the top level
are small and **tracked in git**: the paper hub reads them from a clone it never runs.

- `s1_clips.csv` — baseline 1, System 1 alone: one row per clip, with the outcome
  (`completed`, `died` or `timeout`), the number of decisions, the distance travelled,
  the mean confidence, and the tokens and latency of the calls. Written by `run-s1`.
- `s1_confidence_by_outcome.csv` — confidence and entropy of System 1 alone, by clip
  outcome and by number of decisions before the end of the clip. Written by
  `run-confidence`.
- `s1_confidence_quantiles.csv` — quantiles of the confidence of System 1 alone. The
  trigger threshold of baseline 2 is read here. Written by `run-confidence`.
- `s1s2_clips.csv` — baseline 2, System 1 with hints of System 2: the same columns as
  `s1_clips.csv`; `s2_calls` and the `s2_` columns count the calls to System 2. Written
  by `run-s1s2`.
- `frame_probe.csv` — decisions of System 1 on saved frames at several downscale
  factors, compared with the first factor. Written by `run-frame-probe`.
- `PROVENANCE.json` — the commit, environment, inputs and output checksums of the last
  `invoke run`.

Not tracked:

- `logs/` — one row per decision (`s1_decisions.csv`, `s1s2_decisions.csv`), one row per
  hint (`s1_hints.csv`, `s1s2_hints.csv`, with the text of each hint), and `frames/`,
  the frames saved for the probe.
- `smoke/` — the same layout, written by `--smoke` runs with a made-up game and stub
  models. **Never a result.**
