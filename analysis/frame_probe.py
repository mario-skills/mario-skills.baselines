"""How much do the decisions of System 1 move when the frame is downscaled?

Sends saved frames, one at a time, at several downscale factors, and compares the
probabilities with those at the first factor of the list (the reference).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from analysis import frames, prompts


def probe(system1, frames_dir, factors, max_frames, output_path):
    paths = sorted(Path(frames_dir).glob("*.png"))
    if not paths:
        raise FileNotFoundError(
            f"no saved frame in {frames_dir}. Run `invoke run-s1` first: it saves frames "
            "when `save_frames_every` is above 0 in invoke.yaml.")
    picked = [paths[i] for i in np.linspace(0, len(paths) - 1, min(max_frames, len(paths)),
                                            dtype=int)]
    rows = []
    for path in picked:
        frame = np.asarray(Image.open(path).convert("RGB"))
        reference = None
        for factor in factors:
            decision = system1.decide(frames.encode([frame], factor))
            p = decision.probabilities
            if reference is None:
                reference = p
            rows.append({
                "frame": path.stem, "downscale": factor,
                "height": frame.shape[0] // factor, "width": frame.shape[1] // factor,
                "action": prompts.ACTIONS[int(np.argmax(p))], "confidence": float(p.max()),
                "same_action_as_reference": bool(np.argmax(p) == np.argmax(reference)),
                "total_variation_from_reference": float(0.5 * np.abs(p - reference).sum()),
                "input_tokens": decision.input_tokens, "latency_s": decision.latency_s,
            })
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False)
