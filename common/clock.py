"""The one source of the current time, so that time rules can be tested (NFR-MNT-006)."""

import os
import time


def now() -> float:
    """Seconds since 1970, shifted by CLOCK_OFFSET_SECONDS."""
    return time.time() + float(os.environ.get("CLOCK_OFFSET_SECONDS", "0"))
