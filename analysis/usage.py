"""What this process used while a clip was played: time, CPU and memory.

Everything that plays a clip runs in this process, the emulator included. The models do
not: they answer from the servers of their vendors.
"""

import resource
import time

COLUMNS = ["wall_s", "cpu_s", "peak_rss_mb"]


def start():
    """The clocks before a clip, for `since`."""
    return time.perf_counter(), time.process_time()


def since(started):
    """The columns of the clip table that say what was used since `start`.

    `cpu_s` adds up the threads of the process, so it can exceed `wall_s`. `peak_rss_mb`
    is the peak since the process started, not the peak of the clip.
    """
    wall, cpu = started
    peak_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # in kB on Linux
    return {"wall_s": time.perf_counter() - wall, "cpu_s": time.process_time() - cpu,
            "peak_rss_mb": peak_kb / 1024}
