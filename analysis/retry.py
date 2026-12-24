"""A patient retry for the API calls of a run that lasts days.

A refused call (rate limit, server error, dropped connection) is tried again after a
growing wait, until the waits for that one call add up to `patience_s`. Then the run
stops: the loop saves clip by clip, so the same command resumes it.
"""

import time


class OutOfPatience(RuntimeError):
    """The API kept refusing one call for longer than the patience of the run."""


class Patience:
    FIRST_WAIT_S = 5.0

    def __init__(self, who, retryable, max_wait_s=60.0, patience_s=3600.0, sleep=time.sleep):
        self._who, self._retryable, self._sleep = who, tuple(retryable), sleep
        self._max_wait_s, self._patience_s = max_wait_s, patience_s
        self.retries, self.waited_s = 0, 0.0  # added up over the whole run

    def call(self, function):
        """`function()`, retried. Returns its result and the latency of the call that
        succeeded: waits are not counted in it, and are added up in `self.waited_s`."""
        wait, waited = self.FIRST_WAIT_S, 0.0
        while True:
            start = time.perf_counter()
            try:
                return function(), time.perf_counter() - start
            except self._retryable as error:
                if waited >= self._patience_s:
                    raise OutOfPatience(
                        f"{self._who} refused one call for {waited / 60:.0f} minutes "
                        f"({type(error).__name__}). The clips already played are saved: "
                        "run the same command again to resume.") from error
                wait = min(wait, self._max_wait_s)
                self.retries += 1
                self.waited_s += wait
                waited += wait
                self._sleep(wait)
                wait *= 2
