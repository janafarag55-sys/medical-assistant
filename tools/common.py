"""Shared helpers: call log, disk cache and retry."""
import hashlib
import json
import time
from contextvars import ContextVar

import config

# Every run gets its own list. Each tool call adds one record, which is how we
# measure latency, tokens and tool-call success rate in the evaluation.
_calls: ContextVar = ContextVar("calls", default=None)


def start_log():
    log = []
    _calls.set(log)
    return log


def log_call(tool, ok, seconds, tokens=0, cached=False, waited=0.0, note=""):
    log = _calls.get()
    if log is not None:
        log.append({"tool": tool, "ok": ok, "seconds": round(seconds, 2), "tokens": tokens,
                    "cached": cached, "waited": round(waited, 2), "note": note[:200]})


def _cache_file(key):
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    return config.CACHE_DIR / f"{digest}.json"


def cache_get(key):
    path = _cache_file(key)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def cache_set(key, value):
    config.CACHE_DIR.mkdir(exist_ok=True)
    _cache_file(key).write_text(json.dumps(value), encoding="utf-8")


def with_retry(fn, attempts=3, wait=1.0):
    """Run fn(). On an error wait 1s, 2s, ... and try again. Raises the last error."""
    for i in range(attempts):
        try:
            return fn()
        except Exception:
            if i == attempts - 1:
                raise
            time.sleep(wait * 2 ** i)
