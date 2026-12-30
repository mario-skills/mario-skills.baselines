"""System 2: frames and the probabilities of System 1 in, a short hint in words out."""

import base64
from dataclasses import dataclass

from analysis import prompts
from analysis.retry import Patience


@dataclass
class Advice:
    text: str  # empty when the model gave no usable hint
    latency_s: float
    input_tokens: int
    output_tokens: int
    stop_reason: str
    tool_calls: tuple = ()  # what a System 2 with tools asked for; none here


class StubSystem2:
    """Always the same hint. Sees nothing: for tests of the plumbing."""

    name = "stub"

    def count_input_tokens(self, frames_png, probabilities, stuck=False, start=False):
        return 0

    def advise(self, frames_png, probabilities, stuck=False, start=False):
        return Advice("Keep running right and jump over what is in the way.", 0.0, 0, 0, "stub")


class ClaudeSystem2:
    """A Claude model, through the Messages API.

    Credentials come from the environment (`ant auth login`, or ANTHROPIC_API_KEY).
    No fallback model is configured on purpose: a refusal answered by another model
    would mix two models in one condition. A refusal gives an empty hint and is logged.
    """

    def __init__(self, model, effort, max_tokens, max_wait_s=60.0, patience_s=3600.0):
        import anthropic

        # Rate limits, server errors (overload included) and dropped connections are
        # retried, on top of the client's own short retries.
        self.patience = Patience(
            "System 2", (anthropic.RateLimitError, anthropic.InternalServerError,
                         anthropic.APIConnectionError), max_wait_s, patience_s)
        self.name = model
        self._effort = effort
        self._max_tokens = max_tokens
        self._client = anthropic.Anthropic()

    def _request(self, frames_png, probabilities, stuck, start):
        """What is sent, for a call and for its token count alike."""
        content = [
            {"type": "image", "source": {
                "type": "base64", "media_type": "image/png",
                "data": base64.standard_b64encode(png).decode("ascii")}}
            for png in frames_png
        ]
        content.append({"type": "text",
                        "text": prompts.system2_user_text(probabilities, stuck, start)})
        # `thinking` is left out: Sonnet and Opus 5.6 always think, and `effort` sets how
        # much. The thinking is billed as output tokens.
        return {"model": self.name, "system": prompts.SYSTEM2_SYSTEM,
                "output_config": {"effort": self._effort},
                "messages": [{"role": "user", "content": content}]}

    def count_input_tokens(self, frames_png, probabilities, stuck=False, start=False):
        """The input tokens of a call, from the token-counting endpoint: free, an estimate."""
        request = self._request(frames_png, probabilities, stuck, start)
        return self.patience.call(
            lambda: self._client.messages.count_tokens(**request))[0].input_tokens

    def advise(self, frames_png, probabilities, stuck=False, start=False):
        request = self._request(frames_png, probabilities, stuck, start)
        response, latency = self.patience.call(lambda: self._client.messages.create(
            max_tokens=self._max_tokens, **request))
        text = ""
        if response.stop_reason == "end_turn":
            text = " ".join(b.text for b in response.content if b.type == "text").strip()
        return Advice(text, latency, response.usage.input_tokens,
                      response.usage.output_tokens, response.stop_reason)


def make_system2(kind, model, effort, max_tokens, max_wait_s=60.0, patience_s=3600.0):
    if kind == "stub":
        return StubSystem2()
    if kind == "claude":
        return ClaudeSystem2(model, effort, max_tokens, max_wait_s, patience_s)
    raise ValueError(f"unknown system2 kind: {kind!r} (expected 'claude' or 'stub')")
