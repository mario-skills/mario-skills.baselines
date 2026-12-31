"""How much do the decisions of System 1 move when the frame is downscaled?

Sends frames of the clips it played, one at a time, at several downscale factors, and
compares the probabilities with those at the first factor of the list (the reference).
A run saves no frame: they come from a replay of the recordings.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from analysis import frames, prompts
from analysis.env import FRAME_SKIP, recording_name


def pick(decisions, every, max_frames):
    """The (clip, step) of the frames sent: one decision in `every`, then spread evenly."""
    kept = decisions[decisions["step"] % every == 0].sort_values(["clip_code", "step"])
    chosen = np.linspace(0, len(kept) - 1, min(max_frames, len(kept)), dtype=int)
    return [(row.clip_code, row.step) for row in kept.iloc[chosen].itertuples()]


def recorded_frames(condition_dir, decisions, stimuli):
    """A function: the frames of a clip, one per decision, replayed from its `.bk2`.

    `stimuli` is the folder of the ROM integration. The emulator is opened once: there can
    be one per process.
    """
    import stable_retro as retro

    retro.data.Integrations.add_custom_path(str(Path(stimuli).resolve()))
    clips = decisions.drop_duplicates("clip_code").set_index("clip_code")
    emulator = retro.make("SuperMarioBros-Nes", state=retro.State.NONE, render_mode=None,
                          inttype=retro.data.Integrations.CUSTOM_ONLY)

    def replay(clip_code):
        clip = clips.loc[clip_code]
        movie = retro.Movie(str(Path(condition_dir) / recording_name(
            clip["subject"], clip["run_id"], clip["scene_id"], clip_code)))
        emulator.initial_state = movie.get_state()
        yield emulator.reset()[0]
        movie.step()  # the recording opens with a frame of its own, written by the reset
        played = 0
        while movie.step():
            frame = emulator.step([movie.get_key(button, 0)
                                   for button in range(emulator.num_buttons)])[0]
            played += 1
            if played % FRAME_SKIP == 0:
                yield frame
        if played % FRAME_SKIP:  # the attempt ended in the middle of a decision
            yield frame

    return replay


def toy_frames(env, decisions):
    """The same function for the made-up game, which has no recording: it is played again."""
    clips = {clip.clip_code: clip for clip in env.clips()}

    def replay(clip_code):
        yield env.reset(clips[clip_code])
        for action in decisions.loc[decisions["clip_code"] == clip_code, "action"]:
            yield env.step(action)[0]

    return replay


def frames_at(picked, replay, waited=False):
    """The frame seen at each (clip, step), named `<clip>_<step>`.

    `waited`: the game ran for one decision before step 0 (`wait_first`).
    """
    if waited:
        return [(f"{code}_{step:05d}", frame) for (code, step), (_, frame) in zip(
            picked, frames_at([(code, step + 1) for code, step in picked], replay))]
    found = {}
    for clip_code in dict.fromkeys(code for code, _ in picked):
        steps = {step for code, step in picked if code == clip_code}
        for step, frame in enumerate(replay(clip_code)):
            if step in steps:
                found[clip_code, step] = frame.copy()
            if step == max(steps):
                break
    return [(f"{code}_{step:05d}", found[code, step]) for code, step in picked]


def histories_at(picked, replay, n_frames, waited=False):
    """The last `n_frames` frames seen at each (clip, step), oldest first: what the game sends.

    Fewer at the start of a clip, where there are no earlier frames. `waited`: as above.
    """
    if waited:
        return [(f"{code}_{step:05d}", history) for (code, step), (_, history) in zip(
            picked, histories_at([(code, step + 1) for code, step in picked], replay, n_frames))]
    wanted = {(code, step): [(code, s) for s in range(max(0, step - n_frames + 1), step + 1)]
              for code, step in picked}
    every = list(dict.fromkeys(place for places in wanted.values() for place in places))
    found = dict(zip(every, (frame for _, frame in frames_at(every, replay))))
    return [(f"{code}_{step:05d}", [found[place] for place in wanted[code, step]])
            for code, step in picked]


def probe(system1, named_frames, factors, output_path):
    rows = []
    for name, frame in named_frames:
        reference = None
        for factor in factors:
            decision = system1.decide(frames.encode([frame], factor))
            p = decision.probabilities
            if reference is None:
                reference = p
            rows.append({
                "frame": name, "downscale": factor,
                "height": frame.shape[0] // factor, "width": frame.shape[1] // factor,
                "action": prompts.ACTIONS[int(np.argmax(p))], "confidence": float(p.max()),
                "same_action_as_reference": bool(np.argmax(p) == np.argmax(reference)),
                "total_variation_from_reference": float(0.5 * np.abs(p - reference).sum()),
                "input_tokens": decision.input_tokens, "latency_s": decision.latency_s,
            })
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False)
