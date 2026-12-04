"""Optional Respan tracing, initialized at most once per program run.

Tracing must never prevent classification: any setup or flush failure prints
a warning and the wrapped action still runs.
"""

import os

WARNING = "Tracing unavailable; classification will continue."

_tracer = None
_initialized = False


def get_tracer():
    """Create the Respan tracer on first use and reuse it afterwards."""
    global _tracer, _initialized
    if _initialized:
        return _tracer
    _initialized = True
    if not os.environ.get("RESPAN_API_KEY"):
        print(WARNING)
        return None
    try:
        from respan import Respan

        _tracer = Respan()
    except Exception:  # noqa: BLE001 - tracing is optional, including SDK failures
        print(WARNING)
        _tracer = None
    return _tracer


def traced_call(action):
    """Run action with tracing enabled, flushing traces afterwards."""
    tracer = get_tracer()
    try:
        return action()
    finally:
        if tracer is not None:
            try:
                tracer.flush()
            except Exception:  # noqa: BLE001 - do not hide a completed classification
                print(WARNING)
