"""Play clips with System 1, and optionally System 2, and log every decision.

The logs are saved after every clip, so that a run of several days can be stopped and
resumed with the same command: clips already in the progress file are skipped, unless
the environment records its clips and the recording of one is missing.

The game is paused while either system thinks: the emulator only advances when
`env.step` is called. Latency is logged, never charged to the game.
"""

import json
import shutil
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import frames, prompts, trigger, usage


@dataclass
class Settings:
    condition: str                 # "s1" or "s1s2"
    system1_n_frames: int          # frames sent to System 1 at each decision
    system1_downscale: int         # integer factor applied before sending
    system2_n_frames: int
    system2_downscale: int
    wait_first: bool = False       # let the game run for one decision, no button pressed, first


@dataclass
class Played:
    """One clip, once played: what is logged, and what a memory needs."""

    rows: list        # one per decision
    hints: list       # one per call to System 2
    frames: int       # game frames played
    death_kind: str   # "pit", "enemy", or empty
    seen: list        # the frame seen at each decision, then the last one


def play_clip(env, clip, system1, system2, triggers, settings, keep_frames=False):
    """Play one clip. `seen` is kept only when asked for: it is large."""
    frame = env.reset(clip)
    recent = deque([frame], maxlen=max(settings.system1_n_frames, settings.system2_n_frames))
    waited = env.step(prompts.ACTIONS.index("NOOP")) if settings.wait_first else None
    if waited is not None:  # so that the first decision sees two frames, which show what moves
        frame = waited[0]
        recent.append(frame)
    seen = [frame] if keep_frames else []
    if triggers is not None:
        triggers.reset()
    hint, hint_id, rows, hints, done, step = None, 0, [], [], False, 0

    def ask_system2(fired, probabilities):
        advice = system2.advise(
            frames.encode(list(recent)[-settings.system2_n_frames:], settings.system2_downscale),
            probabilities, stuck=fired in ("stuck", "both"), start=fired == "start")
        hints.append(_hint_row(clip, settings.condition, step, fired, len(hints) + 1, advice))
        return advice.text or hint, len(hints)  # an empty answer keeps the previous hint

    opened = system2 is not None and triggers.opens()
    if opened:  # System 2 speaks first: System 1 decides once, with its hint
        hint, hint_id = ask_system2("start", None)
    while not done:
        history = list(recent)
        decision = system1.decide(
            frames.encode(history[-settings.system1_n_frames:], settings.system1_downscale),
            hint)
        row = _decision_row(clip, settings.condition, step, decision, called_with_hint=hint_id)
        if opened and step == 0:
            row.update(triggered=True, trigger="start")
        fired = triggers.fire(row["confidence"], step) if system2 is not None else ""
        if fired:
            hint, hint_id = ask_system2(fired, decision.probabilities)
            # System 1 decides again with the new hint, on the same frames.
            decision = system1.decide(
                frames.encode(history[-settings.system1_n_frames:], settings.system1_downscale),
                hint)
            first = row
            row = _decision_row(clip, settings.condition, step, decision, called_with_hint=hint_id)
            row.update(triggered=True, trigger=fired,
                       confidence_before_hint=first["confidence"],
                       s1_latency_s=row["s1_latency_s"] + first["s1_latency_s"],
                       s1_input_tokens=row["s1_input_tokens"] + first["s1_input_tokens"])
        over = waited is not None and waited[2]  # died in the wait: this decision changes nothing
        frame, reward, done, info = waited if over else env.step(row["action"])
        recent.append(frame)
        if keep_frames:
            seen.append(frame)
        if triggers is not None:
            triggers.observe(info["x_pos"])
        row.update(reward=reward, x_pos=info["x_pos"])
        rows.append(row)
        step += 1
    for row in rows:
        row.update(outcome=info["outcome"], decisions_to_end=len(rows) - 1 - row["step"])
    return Played(rows, hints, info["frames"], info["death_kind"], seen)


def _hint_row(clip, condition, step, fired, hint_id, advice):
    return {
        "condition": condition, "clip_code": clip.clip_code, "step": step,
        "trigger": fired, "hint_id": hint_id, "hint": advice.text,
        "stop_reason": advice.stop_reason, "latency_s": advice.latency_s,
        "input_tokens": advice.input_tokens, "output_tokens": advice.output_tokens,
        "tool_calls": json.dumps(advice.tool_calls) if advice.tool_calls else "",
    }


def _decision_row(clip, condition, step, decision, called_with_hint):
    p = decision.probabilities
    row = {
        "condition": condition, "subject": clip.subject, "run_id": clip.run_id,
        "clip_code": clip.clip_code, "scene_id": clip.scene_id, "step": step,
        "action": int(np.argmax(p)), "confidence": trigger.confidence(p),
        "entropy": trigger.entropy(p), "triggered": False, "trigger": "",
        "confidence_before_hint": np.nan, "hint_id": called_with_hint,
        "s1_latency_s": decision.latency_s, "s1_input_tokens": decision.input_tokens,
    }
    row.update({f"p_{key}": float(value) for key, value in zip(prompts.ACTION_KEYS, p)})
    return row


def summarise_clip(clip, played, settings, system1_name, system2_name, used, retries):
    """One row per clip: what happened, and what it cost.

    `used` holds the time, CPU and memory of the clip, and `retries` the refused calls and
    the seconds waited. `retries` stays last: `_finished_clips` reads the last column to
    find a line cut short.
    """
    rows, hints, frames = played.rows, played.hints, played.frames
    return {
        "condition": settings.condition, "subject": clip.subject, "run_id": clip.run_id,
        "clip_code": clip.clip_code, "scene_id": clip.scene_id,
        "human_outcome": clip.human_outcome, "outcome": rows[-1]["outcome"],
        "decisions": len(rows), "frames": frames,
        "x_traveled": rows[-1]["x_pos"] - rows[0]["x_pos"],
        "mean_confidence": float(np.mean([row["confidence"] for row in rows])),
        "system1": system1_name,
        # A hint makes System 1 decide again, except the one it starts with.
        "s1_calls": len(rows) + sum(hint["trigger"] != "start" for hint in hints),
        "s1_input_tokens": sum(r["s1_input_tokens"] for r in rows),
        "s1_latency_s": sum(r["s1_latency_s"] for r in rows),
        "system2": system2_name, "s2_calls": len(hints),
        "s2_input_tokens": sum(h["input_tokens"] for h in hints),
        "s2_output_tokens": sum(h["output_tokens"] for h in hints),
        "s2_latency_s": sum(h["latency_s"] for h in hints),
        "human_frames": clip.human_frames, "frame_limit": clip.max_frames,
        "within_human_time": (rows[-1]["outcome"] == "completed"
                              and frames <= clip.human_frames),
        **used, "death_kind": played.death_kind, **retries,
    }


HINT_COLUMNS = ["condition", "clip_code", "step", "trigger", "hint_id", "hint",
                "stop_reason", "latency_s", "input_tokens", "output_tokens", "tool_calls"]


def _retry_counters(system1, system2):
    """Refused calls and seconds waited so far; zero for a stub, which never waits."""
    counters = {}
    for prefix, system in (("s1", system1), ("s2", system2)):
        patience = getattr(system, "patience", None)
        counters[f"{prefix}_retries"] = patience.retries if patience else 0
        counters[f"{prefix}_waited_s"] = patience.waited_s if patience else 0.0
    return counters


def _append(path, rows, columns=None):
    """Add rows to a table on disk; the header is written with the first rows."""
    path = Path(path)
    pd.DataFrame(rows, columns=columns).to_csv(path, mode="a", header=not path.is_file(),
                                               index=False)


def _writable(path):
    """Make a log that was saved in a datalad dataset ready for new rows.

    A saved file is a link into the annex, which is read-only: the link is replaced
    by a copy of its file. A link whose file is not on this machine is an error: going
    on without it would start the log, and the run, from nothing.
    """
    path = Path(path)
    if not path.is_symlink():
        return
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is saved in the dataset of the experiment, but its content is not on "
            "this machine: run `invoke get-output-dataset --name <experiment> --content`.")
    copy = path.with_name(path.name + ".copy")
    shutil.copyfile(path, copy)  # the content only: the annexed file is read-only
    copy.replace(path)


# The columns added since the first runs, in their order: to the progress file, right
# before the retry columns, and to each log, right before the column named.
ADDED_COLUMNS = ["human_frames", "frame_limit", "within_human_time", *usage.COLUMNS,
                 "death_kind"]
ADDED_TO_DECISIONS = (["trigger"], "confidence_before_hint")
ADDED_TO_HINTS = (["trigger"], "hint_id")
ADDED_LAST_TO_HINTS = (["tool_calls"], None)


def _add_missing_columns(table_path, added=ADDED_COLUMNS, before="s1_retries"):
    """Give an older table the columns it lacks, empty for the rows it holds.

    Rows are added by position, not by name: without this, the new rows would be
    longer than the header. The values are kept as text, exactly as they were written.
    """
    if not Path(table_path).is_file():
        return
    table = pd.read_csv(table_path, dtype=str, keep_default_na=False)
    if all(name in table.columns for name in added):
        return
    names = [name for name in table.columns if name not in added]
    position = len(names) if before is None else names.index(before)
    names[position:position] = added
    table.reindex(columns=names, fill_value="").to_csv(table_path, index=False)


def _unrecorded(env, clips):
    """Codes of the clips whose recording should exist and is not there.

    A recording saved in a datalad dataset is a link into its annex: the link counts,
    whether or not the file behind it is on this machine.
    """
    paths = {clip.clip_code: env.recording(clip) for clip in clips}
    return {code for code, path in paths.items()
            if path is not None and not (path.is_symlink() or path.exists())}


def _finished_clips(progress_path, log_paths, unrecorded=()):
    """The clips already played, read from the progress file.

    A run can be stopped in the middle of a clip, or of a write: a last line cut short
    is dropped from the progress file, and the rows of a clip that is not in the
    progress file are dropped from the logs, so that the clip is played again once.
    The same goes for a clip in `unrecorded`: played, but its recording is missing.
    """
    progress_path = Path(progress_path)
    if not progress_path.is_file():
        for path in log_paths:
            Path(path).unlink(missing_ok=True)
        return set()
    progress = pd.read_csv(progress_path, dtype={"clip_code": str})
    complete = progress.dropna(subset=[progress.columns[-1]])
    lost = complete["clip_code"].isin(set(unrecorded))
    if lost.any():
        print(f"  {lost.sum()} clip(s) played without a recording: played again")
        complete = complete[~lost]
    if len(complete) < len(progress):
        complete.to_csv(progress_path, index=False)
    finished = set(complete["clip_code"])
    for path in log_paths:
        if Path(path).is_file():
            log = pd.read_csv(path, dtype={"clip_code": str})
            if not log["clip_code"].isin(finished).all():
                log[log["clip_code"].isin(finished)].to_csv(path, index=False)
    return finished


def is_fresh(clips_path, clips):
    """Whether a clip table holds every clip that the current run asks for.

    A table left by a shorter run (`--max-clips`) is stale. One that holds more clips
    than asked is fresh. Only the clips are compared, not the settings: an experiment is
    one set of settings (handbook decision 0020).
    """
    played = set(pd.read_csv(clips_path, dtype={"clip_code": str})["clip_code"])
    return {clip.clip_code for clip in clips} <= played


def _task_boundary(memory, previous, clip):
    """Tell the memory that a run ended and that another starts: MariHA's task boundary.

    A resumed run passes here for its finished clips too, so the end of a task can be told
    twice: a memory must do nothing the second time.
    """
    if memory is None or (previous is not None and previous.run_id == clip.run_id):
        return
    if previous is not None:
        memory.on_task_end(previous.run_index)
    memory.on_task_start(clip.run_index, clip.run_id)


def play(env, system1, system2, triggers, settings, decisions_path, hints_path,
         clips_path, progress_path=None, memory=None, last_task_ends=True):
    """Play every clip of `env` that is not played yet, saving after each clip.

    Writes the decision log, the hint log and the progress file (one row per clip
    played so far). When every clip is played, the progress file is copied to the
    clip table: the clip table exists only for a finished run.

    `memory` is told what happens, with the names of MariHA's hooks (a task is a run):
    `on_task_start(task_idx, run_id)`, `on_episode_start(clip)`, `on_episode_end(clip,
    played)` and `on_task_end(task_idx)`, where MariHA updates an agent. With
    `last_task_ends=False` the last run is left open: for `--max-clips`, which stops in the
    middle of a run that a later command goes on with.
    """
    decisions_path, hints_path, clips_path = map(Path, (decisions_path, hints_path, clips_path))
    if progress_path is None:
        progress_path = decisions_path.with_name(f"{settings.condition}_clips_progress.csv")
    for path in (decisions_path, hints_path, clips_path, progress_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    for path in (decisions_path, hints_path, progress_path):
        _writable(path)
    clips = env.clips()
    finished = _finished_clips(progress_path, [decisions_path, hints_path],
                               _unrecorded(env, clips))
    _add_missing_columns(progress_path)
    _add_missing_columns(decisions_path, *ADDED_TO_DECISIONS)
    _add_missing_columns(hints_path, *ADDED_TO_HINTS)
    _add_missing_columns(hints_path, *ADDED_LAST_TO_HINTS)
    if finished:
        print(f"  resuming: {len(finished)} clip(s) already played")
    previous = None
    for index, clip in enumerate(clips):
        _task_boundary(memory, previous, clip)
        previous = clip
        if clip.clip_code in finished:
            continue
        if memory is not None:
            memory.on_episode_start(clip)
        before, started = _retry_counters(system1, system2), usage.start()
        played = play_clip(env, clip, system1, system2, triggers, settings,
                           keep_frames=memory is not None)
        rows, hints = played.rows, played.hints
        used = usage.since(started)
        after = _retry_counters(system1, system2)
        summary = summarise_clip(
            clip, played, settings, system1.name,
            system2.name if system2 is not None else "none", used,
            {key: after[key] - before[key] for key in after})
        if memory is not None:  # before the progress file, or a stop would lose the episode
            memory.on_episode_end(clip, played)
        _append(decisions_path, rows)
        _append(hints_path, hints, HINT_COLUMNS)
        _append(progress_path, [summary])  # last: this line is what marks the clip as played
        print(f"  clip {index + 1}/{len(clips)} {clip.clip_code} {clip.scene_id}: "
              f"{summary['outcome']} after {len(rows)} decisions, {len(hints)} hint(s)",
              flush=True)
    if memory is not None and previous is not None and last_task_ends:
        memory.on_task_end(previous.run_index)
    env.close()
    shutil.copyfile(progress_path, clips_path)
