"""Play clips with System 1, and optionally System 2, and log every decision.

The game is paused while either system thinks: the emulator only advances when
`env.step` is called. Latency is logged, never charged to the game.
"""

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from analysis import frames, prompts, trigger


@dataclass
class Settings:
    condition: str                 # "s1" or "s1s2"
    system1_n_frames: int          # frames sent to System 1 at each decision
    system1_downscale: int         # integer factor applied before sending
    system2_n_frames: int
    system2_downscale: int
    save_frames_every: int = 0     # save one frame every N decisions (0: none)
    frames_dir: Path | None = None


def play_clip(env, clip, system1, system2, confidence_trigger, settings):
    """Play one clip. Returns (decision rows, hint rows)."""
    frame = env.reset(clip)
    recent = deque([frame], maxlen=max(settings.system1_n_frames, settings.system2_n_frames))
    if confidence_trigger is not None:
        confidence_trigger.reset()
    hint, hint_id, rows, hints, done, step = None, 0, [], [], False, 0
    while not done:
        history = list(recent)
        decision = system1.decide(
            frames.encode(history[-settings.system1_n_frames:], settings.system1_downscale),
            hint)
        row = _decision_row(clip, settings.condition, step, decision, called_with_hint=hint_id)
        if system2 is not None and confidence_trigger.fire(row["confidence"], step):
            advice = system2.advise(
                frames.encode(history[-settings.system2_n_frames:], settings.system2_downscale),
                decision.probabilities)
            hint_id += 1
            hint = advice.text or hint  # an empty answer keeps the previous hint
            hints.append({
                "condition": settings.condition, "clip_code": clip.clip_code, "step": step,
                "hint_id": hint_id, "hint": advice.text, "stop_reason": advice.stop_reason,
                "latency_s": advice.latency_s, "input_tokens": advice.input_tokens,
                "output_tokens": advice.output_tokens,
            })
            # System 1 decides again with the new hint, on the same frames.
            decision = system1.decide(
                frames.encode(history[-settings.system1_n_frames:], settings.system1_downscale),
                hint)
            first = row
            row = _decision_row(clip, settings.condition, step, decision, called_with_hint=hint_id)
            row.update(triggered=True, confidence_before_hint=first["confidence"],
                       s1_latency_s=row["s1_latency_s"] + first["s1_latency_s"],
                       s1_input_tokens=row["s1_input_tokens"] + first["s1_input_tokens"])
        _save_frame(settings, clip, step, frame)
        frame, reward, done, info = env.step(row["action"])
        recent.append(frame)
        row.update(reward=reward, x_pos=info["x_pos"])
        rows.append(row)
        step += 1
    for row in rows:
        row.update(outcome=info["outcome"], decisions_to_end=len(rows) - 1 - row["step"])
    return rows, hints


def _decision_row(clip, condition, step, decision, called_with_hint):
    p = decision.probabilities
    row = {
        "condition": condition, "subject": clip.subject, "run_id": clip.run_id,
        "clip_code": clip.clip_code, "scene_id": clip.scene_id, "step": step,
        "action": int(np.argmax(p)), "confidence": trigger.confidence(p),
        "entropy": trigger.entropy(p), "triggered": False, "confidence_before_hint": np.nan,
        "hint_id": called_with_hint, "s1_latency_s": decision.latency_s,
        "s1_input_tokens": decision.input_tokens,
    }
    row.update({f"p_{key}": float(value) for key, value in zip(prompts.ACTION_KEYS, p)})
    return row


def _save_frame(settings, clip, step, frame):
    if settings.save_frames_every and step % settings.save_frames_every == 0:
        settings.frames_dir.mkdir(parents=True, exist_ok=True)
        Image.fromarray(frame).save(settings.frames_dir / f"{clip.clip_code}_{step:05d}.png")


def summarise_clip(clip, rows, hints, settings, system1_name, system2_name):
    """One row per clip: what happened, and what it cost."""
    return {
        "condition": settings.condition, "subject": clip.subject, "run_id": clip.run_id,
        "clip_code": clip.clip_code, "scene_id": clip.scene_id,
        "human_outcome": clip.human_outcome, "outcome": rows[-1]["outcome"],
        "decisions": len(rows), "x_traveled": rows[-1]["x_pos"] - rows[0]["x_pos"],
        "mean_confidence": float(np.mean([row["confidence"] for row in rows])),
        "system1": system1_name, "s1_input_tokens": sum(r["s1_input_tokens"] for r in rows),
        "s1_latency_s": sum(r["s1_latency_s"] for r in rows),
        "system2": system2_name, "s2_calls": len(hints),
        "s2_input_tokens": sum(h["input_tokens"] for h in hints),
        "s2_output_tokens": sum(h["output_tokens"] for h in hints),
        "s2_latency_s": sum(h["latency_s"] for h in hints),
    }


def play(env, system1, system2, confidence_trigger, settings, decisions_path, hints_path,
         clips_path):
    """Play every clip of `env`; write the decision log, the hint log and the clip table."""
    all_rows, all_hints, summaries = [], [], []
    clips = env.clips()
    for index, clip in enumerate(clips):
        rows, hints = play_clip(env, clip, system1, system2, confidence_trigger, settings)
        all_rows += rows
        all_hints += hints
        summaries.append(summarise_clip(clip, rows, hints, settings, system1.name,
                                        system2.name if system2 is not None else "none"))
        print(f"  clip {index + 1}/{len(clips)} {clip.clip_code} {clip.scene_id}: "
              f"{summaries[-1]['outcome']} after {len(rows)} decisions, {len(hints)} hint(s)")
    env.close()
    for path in (decisions_path, hints_path, clips_path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_rows).to_csv(decisions_path, index=False)
    hint_columns = ["condition", "clip_code", "step", "hint_id", "hint", "stop_reason",
                    "latency_s", "input_tokens", "output_tokens"]
    pd.DataFrame(all_hints, columns=hint_columns).to_csv(hints_path, index=False)
    pd.DataFrame(summaries).to_csv(clips_path, index=False)
