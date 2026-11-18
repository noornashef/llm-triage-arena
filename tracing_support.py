"""Optional Respan initialization must never prevent classification."""

import os


def traced_call(action):
    tracer = None
    if os.environ.get("RESPAN_API_KEY"):
        try:
            from respan import Respan

            tracer = Respan()
        except Exception:  # noqa: BLE001 - tracing is optional, including SDK failures
            print("Tracing unavailable; classification will continue.")
    else:
        print("Tracing unavailable; classification will continue.")
    try:
        return action()
    finally:
        if tracer is not None:
            try:
                tracer.flush()
            except Exception:  # noqa: BLE001 - do not hide a completed classification
                print("Tracing unavailable; classification will continue.")
