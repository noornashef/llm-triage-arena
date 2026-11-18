"""Sequential, uncached evaluation runner; scoring is a separate stage."""

import json
from pathlib import Path

from classification import MODEL_IDS, classify

METHODS = ("rules", "local", "hosted", "jev", "mercury")
HOSTED = frozenset(("hosted", "jev", "mercury"))
EVAL_PATH = Path(__file__).with_name("eval.jsonl")
RESULTS_PATH = Path("results/comparison.jsonl")


def load_evaluation(path=EVAL_PATH):
    """Read the 24 inputs once, retaining file order and rejecting duplicates."""
    with Path(path).open(encoding="utf-8") as file:
        messages = [json.loads(line) for line in file if line.strip()]
    ids = [message["id"] for message in messages]
    if len(messages) != 24 or len(set(ids)) != 24:
        raise ValueError("Expected 24 distinct evaluation messages")
    return messages


def _attempt_details(attempt):
    metadata = attempt.metadata
    return {
        "status": attempt.status,
        "attempt_seconds": attempt.attempt_seconds,
        "usage": metadata.get("usage"),
        "cost": metadata.get("cost"),
        "loading_seconds": metadata.get("loading_seconds"),
        "error": attempt.error,
    }


def _result_row(message_id, method, result):
    return {
        "id": message_id,
        "method": method,
        "model_id": None if method == "rules" else result.model_id,
        "status": "success" if result.route is not None else "error",
        "prediction": result.route.model_dump() if result.route is not None else None,
        "error": result.error,
        "attempts": len(result.attempts),
        "elapsed_seconds": result.elapsed_seconds,
        "attempt_details": [_attempt_details(a) for a in result.attempts],
    }


def _skipped_row(message_id, method, reason):
    return {
        "id": message_id,
        "method": method,
        "model_id": MODEL_IDS[method],
        "status": "skipped",
        "prediction": None,
        "error": reason,
        "attempts": 0,
        "elapsed_seconds": None,
        "attempt_details": [],
    }


def _access_problem(result):
    """Return a terminal hosted access reason, or None for a transient failure."""
    if result.error == "HTTP 402":
        return "Shared balance exhausted"
    if result.error in ("HTTP 401", "HTTP 403", "HTTP 404"):
        return f"Hosted method unavailable ({result.error})"
    if result.error == "Missing configuration or response field" and not result.attempts:
        return "Hosted key or configuration unavailable"
    return None


def run_comparison(*, messages=None, output=RESULTS_PATH):
    """Run message-major, one attempt at a time, and retain every result row.

    The caller must confirm paid calls and replacement of the output first.
    Call comparison_table.run_and_report for the final table and completion text.
    """
    messages = load_evaluation() if messages is None else messages
    if len(messages) != 24 or len({m["id"] for m in messages}) != 24:
        raise ValueError("Expected 24 distinct evaluation messages")

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_name(output.name + ".pending")
    unavailable = {}
    shared_balance_exhausted = False
    rows = []

    # Replace a previous complete comparison only after all 120 rows are saved.
    with pending.open("w", encoding="utf-8") as file:
        for position, message in enumerate(messages, start=1):
            for method in METHODS:
                reason = (
                    "Shared balance exhausted"
                    if shared_balance_exhausted and method in HOSTED
                    else unavailable.get(method)
                )
                if reason:
                    row = _skipped_row(message["id"], method, reason)
                    print(f"Skipped | method={method} | id={message['id']} | reason={reason}")
                else:
                    print(f"Classifying | method={method} | id={message['id']} | {position}/24")
                    result = classify(
                        method, message["subject"], message["body"],
                        message_id=message["id"], local_cache=False,
                    )
                    row = _result_row(message["id"], method, result)
                    print(
                        f"Final | method={method} | id={message['id']} | "
                        f"status={row['status']} | total seconds={result.elapsed_seconds:.3f}"
                    )
                    if method in HOSTED:
                        problem = _access_problem(result)
                        if problem == "Shared balance exhausted":
                            shared_balance_exhausted = True
                        elif problem:
                            unavailable[method] = problem
                rows.append(row)
                file.write(json.dumps(row) + "\n")
                file.flush()
    pending.replace(output)
    return rows
