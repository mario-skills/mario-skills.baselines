"""System 1: frames and an optional hint in, a probability for each action out."""

import base64
import time
from dataclasses import dataclass

import numpy as np

from analysis import prompts


@dataclass
class Decision:
    probabilities: np.ndarray  # one per action, in the order of prompts.ACTIONS
    latency_s: float
    input_tokens: int


class StubSystem1:
    """Seeded random probabilities that lean right. Sees nothing: for tests of the plumbing."""

    name = "stub"

    def __init__(self, seed=0):
        self._rng = np.random.default_rng(seed)

    def decide(self, frames_png, hint=None):
        weights = np.ones(len(prompts.ACTIONS))
        weights[1:5] = 4.0  # the four actions that go right
        concentration = 0.3 if hint is None else 0.6
        return Decision(self._rng.dirichlet(weights * concentration), 0.0, 0)


class GeminiSystem1:
    """Gemini Decision 2, through one multiple-choice question of the Decisions API.

    Reads the key from GEMINI_API_KEY. `resolution` is the API's own setting for how
    finely it reads an image (low, medium, high, ultra_high); it is separate from the
    downscaling done before the frames are sent.
    """

    def __init__(self, model, resolution):
        from google import genai

        self.name = model
        self._resolution = resolution
        self._client = genai.Client(http_options={"api_version": "v1beta"})
        self._questions = {
            "action": {
                "type": "choice",
                "instructions": prompts.SYSTEM1_INSTRUCTIONS,
                "criteria": prompts.ACTION_CRITERIA,
            }
        }

    def decide(self, frames_png, hint=None):
        content = [{"type": "text", "text": prompts.SYSTEM1_CONTEXT}]
        for png in frames_png:
            content.append({
                "type": "image",
                "data": base64.b64encode(png).decode("ascii"),
                "mime_type": "image/png",
                "resolution": self._resolution,
            })
        if hint:
            content.append({"type": "text", "text": prompts.SYSTEM1_HINT_PREFIX + hint})
        start = time.perf_counter()
        result = self._client.decisions.create(
            model=self.name, input=content, questions=self._questions)
        latency = time.perf_counter() - start
        by_key = result.answers["action"].probabilities
        probabilities = np.array([by_key[key] for key in prompts.ACTION_KEYS], dtype=float)
        return Decision(probabilities / probabilities.sum(), latency,
                        int(result.usage.total_input_tokens or 0))


def make_system1(kind, model, resolution, seed):
    if kind == "stub":
        return StubSystem1(seed)
    if kind == "gemini":
        return GeminiSystem1(model, resolution)
    raise ValueError(f"unknown system1 kind: {kind!r} (expected 'gemini' or 'stub')")
