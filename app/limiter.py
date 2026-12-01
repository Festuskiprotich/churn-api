import os

from slowapi import Limiter
from slowapi.util import get_remote_address


def _rate_limit() -> str:
    return os.getenv("RATE_LIMIT_PER_MINUTE", "60") + "/minute"


limiter = Limiter(key_func=get_remote_address, default_limits=[_rate_limit()])
