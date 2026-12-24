"""System 1: frames and an optional hint in, a probability for each action out."""

import base64
import os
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

    Two ways in, chosen by `backend`:

    - "developer": the Gemini Developer API, with the key in GEMINI_API_KEY.
    - "vertex": Vertex AI, with `gcloud auth application-default login`, a Google
      Cloud project and a location.

    `resolution` is the API's own setting for how finely it reads an image (low,
    medium, high, ultra_high); it is separate from the downscaling done before the
    frames are sent.
    """

    # The client already retries a refused call for about two minutes on its own, so
    # a few attempts here already mean a long wait.
    FIRST_WAIT_S, MAX_WAIT_S, MAX_ATTEMPTS = 5.0, 60.0, 4

    def __init__(self, model, resolution, backend="developer", project=None, location=None):
        from google import genai

        self.rate_limited, self.waited_s = 0, 0.0

        self.name = model
        self._resolution = resolution
        if backend == "developer":
            self._client = genai.Client(http_options={"api_version": "v1beta"})
        elif backend == "vertex":
            # project=None lets the client read GOOGLE_CLOUD_PROJECT. The API version is
            # left to the client: Vertex AI answers 404 to "v1beta".
            project = project or os.environ.get("GOOGLE_CLOUD_PROJECT")
            if not project:
                raise ValueError("no Google Cloud project: set GOOGLE_CLOUD_PROJECT.")
            self._client = genai.Client(vertexai=True, project=project, location=location)
        else:
            raise ValueError(f"unknown backend: {backend!r} (expected 'developer' or 'vertex')")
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
        result, latency = self._create(content)
        by_key = result.answers["action"].probabilities
        probabilities = np.array([by_key[key] for key in prompts.ACTION_KEYS], dtype=float)
        return Decision(probabilities / probabilities.sum(), latency,
                        int(result.usage.total_input_tokens or 0))


    def _create(self, content):
        """One call, retried with a growing wait when the API says the rate is too high.

        Returns the result and the latency of the call that succeeded: waits are
        not counted, and are added up in `self.waited_s`.
        """
        from google.genai._interactions_errors import RateLimitError

        wait = self.FIRST_WAIT_S
        for attempt in range(self.MAX_ATTEMPTS):
            start = time.perf_counter()
            try:
                result = self._client.decisions.create(
                    model=self.name, input=content, questions=self._questions)
                return result, time.perf_counter() - start
            except RateLimitError:
                if attempt == self.MAX_ATTEMPTS - 1:
                    raise
                self.rate_limited += 1
                self.waited_s += wait
                time.sleep(wait)
                wait = min(2 * wait, self.MAX_WAIT_S)


def make_system1(kind, model, resolution, seed, backend="developer", project=None,
                 location=None):
    if kind == "stub":
        return StubSystem1(seed)
    if kind == "gemini":
        return GeminiSystem1(model, resolution, backend, project, location)
    raise ValueError(f"unknown system1 kind: {kind!r} (expected 'gemini' or 'stub')")
