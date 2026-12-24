"""System 2: frames and the probabilities of System 1 in, a short hint in words out."""

import base64
import time
from dataclasses import dataclass

from analysis import prompts


@dataclass
class Advice:
    text: str  # empty when the model gave no usable hint
    latency_s: float
    input_tokens: int
    output_tokens: int
    stop_reason: str


class StubSystem2:
    """Always the same hint. Sees nothing: for tests of the plumbing."""

    name = "stub"

    def advise(self, frames_png, probabilities):
        return Advice("Keep running right and jump over what is in the way.", 0.0, 0, 0, "stub")


class ClaudeSystem2:
    """A Claude model, through the Messages API.

    Credentials come from the environment (`ant auth login`, or ANTHROPIC_API_KEY).
    No fallback model is configured on purpose: a refusal answered by another model
    would mix two models in one condition. A refusal gives an empty hint and is logged.
    """

    def __init__(self, model, effort, max_tokens):
        import anthropic

        self.name = model
        self._effort = effort
        self._max_tokens = max_tokens
        self._client = anthropic.Anthropic()

    def advise(self, frames_png, probabilities):
        content = [
            {"type": "image", "source": {
                "type": "base64", "media_type": "image/png",
                "data": base64.standard_b64encode(png).decode("ascii")}}
            for png in frames_png
        ]
        content.append({"type": "text", "text": prompts.system2_user_text(probabilities)})
        start = time.perf_counter()
        response = self._client.messages.create(
            model=self.name,
            max_tokens=self._max_tokens,
            system=prompts.SYSTEM2_SYSTEM,
            output_config={"effort": self._effort},
            messages=[{"role": "user", "content": content}],
        )
        latency = time.perf_counter() - start
        text = ""
        if response.stop_reason == "end_turn":
            text = " ".join(b.text for b in response.content if b.type == "text").strip()
        return Advice(text, latency, response.usage.input_tokens,
                      response.usage.output_tokens, response.stop_reason)


def make_system2(kind, model, effort, max_tokens):
    if kind == "stub":
        return StubSystem2()
    if kind == "claude":
        return ClaudeSystem2(model, effort, max_tokens)
    raise ValueError(f"unknown system2 kind: {kind!r} (expected 'claude' or 'stub')")
