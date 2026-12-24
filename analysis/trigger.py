"""When System 2 is called: low confidence of System 1."""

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
    """Fires when confidence is below `threshold`, at most once per `refractory` decisions."""

    def __init__(self, threshold, refractory):
        self.threshold = threshold
        self.refractory = refractory
        self.reset()

    def reset(self):
        """Forget the last firing: called at the start of each clip."""
        self._last = None

    def fire(self, value, step):
        if value >= self.threshold:
            return False
        if self._last is not None and step - self._last <= self.refractory:
            return False
        self._last = step
        return True
