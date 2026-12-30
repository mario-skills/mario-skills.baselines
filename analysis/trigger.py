"""When System 2 is called: a clip that starts, low confidence of System 1, a stuck player."""

from collections import deque

import numpy as np


def confidence(probabilities):
    """Probability of the winning action: from 1/n (uniform) to 1."""
    return float(np.max(probabilities))


def entropy(probabilities):
    """Shannon entropy in nats. Logged beside the confidence, not used to trigger."""
    p = np.asarray(probabilities, dtype=float)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


class ConfidenceTrigger:
    """Wants a call when the confidence of System 1 is below `threshold`."""

    def __init__(self, threshold):
        self.threshold = threshold

    def wants(self, value):
        return value < self.threshold


class StuckTrigger:
    """Wants a call when Mario advanced by less than `min_pixels` over `window` decisions.

    The position is read from the state of the game, not from the frames: privileged
    information, used only to decide when to call and never shown to a model as a number
    (handbook decision 0026).
    """

    def __init__(self, window, min_pixels):
        self.min_pixels = min_pixels
        self._positions = deque(maxlen=window + 1)

    def reset(self):
        self._positions.clear()

    def observe(self, x_pos):
        """The position after a decision was played."""
        self._positions.append(x_pos)

    def wants(self):
        return (len(self._positions) == self._positions.maxlen
                and self._positions[-1] - self._positions[0] < self.min_pixels)


class Triggers:
    """The triggers under one refractory period: at most one call per `refractory` decisions.

    `fire` returns the name of what fired, `start`, `confidence`, `stuck` or `both` (the last
    two), or an empty string. Without `stuck`, only the confidence calls: the baseline of
    decision 0018. With `start`, System 2 speaks first in every clip (decision 0028): the
    loop asks `opens` before System 1 decides anything.
    """

    def __init__(self, low_confidence, refractory, stuck=None, start=False):
        self.low_confidence = low_confidence
        self.refractory = refractory
        self.stuck = stuck
        self.start = start
        self.reset()

    def reset(self):
        """Forget the last firing and the positions: called at the start of each clip."""
        self._last = None
        if self.stuck is not None:
            self.stuck.reset()

    def observe(self, x_pos):
        if self.stuck is not None:
            self.stuck.observe(x_pos)

    def opens(self):
        """Whether System 2 is called before the first decision; counts as a call."""
        if self.start:
            self._last = 0
        return self.start

    def fire(self, value, step):
        low = self.low_confidence is not None and self.low_confidence.wants(value)
        stuck = self.stuck is not None and self.stuck.wants()
        if not (low or stuck):
            return ""
        if self._last is not None and step - self._last <= self.refractory:
            return ""
        self._last = step
        return "both" if low and stuck else "stuck" if stuck else "confidence"


def make_triggers(threshold, refractory, stuck=None, start=False):
    """The triggers from the settings of invoke.yaml; `stuck` is None or its two settings."""
    return Triggers(None if threshold is None else ConfidenceTrigger(threshold), refractory,
                    StuckTrigger(stuck["window"], stuck["min_pixels"]) if stuck else None, start)
