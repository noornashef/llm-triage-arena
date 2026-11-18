"""Score saved evaluation rows by ID and print one comparison table."""

import json
import math
from pathlib import Path

from comparison_runner import METHODS, RESULTS_PATH, load_evaluation, run_comparison
from routing_schema import Route

LABELS_PATH = Path(__file__).with_name("labels.jsonl")


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Invalid {name}")
    return value


def load_labels(path=LABELS_PATH):
    """Use IDs rather than relying on the order of the labels file."""
    labels = {}
    with Path(path).open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            item = json.loads(line)
            message_id = item.pop("id")
            if message_id in labels:
                raise ValueError(f"Duplicate label ID: {message_id}")
            labels[message_id] = Route.model_validate(item)
    return labels


def validate_rows(rows, eval_ids):
    """Reject incomplete or malformed saved comparisons before scoring."""
    if len(eval_ids) != 24 or len(set(eval_ids)) != 24 or len(rows) != 120:
        raise ValueError("Expected 24 evaluation IDs and 120 comparison rows")
    expected = {(message_id, method) for message_id in eval_ids for method in METHODS}
    seen = set()
    for row in rows:
        pair = (row["id"], row["method"])
        if pair not in expected or pair in seen:
            raise ValueError(f"Unexpected or duplicate comparison row: {pair}")
        seen.add(pair)
        status = row["status"]
        attempts = row["attempts"]
        details = row["attempt_details"]
        if status not in ("success", "error", "skipped"):
            raise ValueError(f"Invalid status for {pair}")
        if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 0:
            raise ValueError(f"Invalid attempts for {pair}")
        if not isinstance(details, list) or len(details) != attempts:
            raise ValueError(f"Invalid attempt details for {pair}")
        if row["method"] == "rules":
            valid_model = row["model_id"] is None
        else:
            valid_model = isinstance(row["model_id"], str) and bool(row["model_id"])
        if not valid_model:
            raise ValueError(f"Invalid model ID for {pair}")
        if status == "success":
            if attempts == 0 or details[-1]["status"] != "success":
                raise ValueError(f"Missing successful attempt for {pair}")
            Route.model_validate(row["prediction"])
            if row["error"] is not None:
                raise ValueError(f"Unexpected error for {pair}")
        elif row["prediction"] is not None or not isinstance(row["error"], str):
            raise ValueError(f"Invalid failure or skip for {pair}")
        elif status == "error" and attempts and details[-1]["status"] != "error":
            raise ValueError(f"Invalid final attempt for {pair}")
        if status == "skipped":
            if attempts != 0 or row["elapsed_seconds"] is not None:
                raise ValueError(f"Invalid skipped row for {pair}")
        else:
            _number(row["elapsed_seconds"], "elapsed_seconds")
        for detail in details:
            if detail["status"] not in ("success", "error"):
                raise ValueError(f"Invalid attempt status for {pair}")
            _number(detail["attempt_seconds"], "attempt_seconds")
            for name in ("cost", "loading_seconds"):
                if detail[name] is not None:
                    _number(detail[name], name)
            if detail["usage"] is not None and not isinstance(detail["usage"], dict):
                raise ValueError(f"Invalid usage for {pair}")
    if seen != expected:
        raise ValueError("Missing comparison rows")


def read_saved(path=RESULTS_PATH, *, eval_ids=None):
    """Read and validate saved JSONL without making model calls."""
    eval_ids = [m["id"] for m in load_evaluation()] if eval_ids is None else eval_ids
    with Path(path).open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]
    validate_rows(rows, eval_ids)
    return rows


def score(rows, *, eval_ids=None, labels_path=LABELS_PATH):
    """Return table data; failed and skipped rows count as wrong out of 24."""
    eval_ids = [m["id"] for m in load_evaluation()] if eval_ids is None else eval_ids
    validate_rows(rows, eval_ids)
    labels = load_labels(labels_path)
    if any(message_id not in labels for message_id in eval_ids):
        raise ValueError("Evaluation labels are incomplete")
    by_method = {method: [] for method in METHODS}
    for row in rows:
        by_method[row["method"]].append(row)

    scores = []
    for method in METHODS:
        group = by_method[method]
        successes = [row for row in group if row["status"] == "success"]
        attempted = [row for row in group if row["status"] != "skipped"]
        first_success = [
            row for row in successes
            if row["attempts"] == 1 and row["attempt_details"][0]["status"] == "success"
        ]
        correct_department = sum(
            row["prediction"]["department"] == labels[row["id"]].department
            for row in successes
        )
        correct_full = sum(
            Route.model_validate(row["prediction"]) == labels[row["id"]]
            for row in successes
        )
        details = [detail for row in group for detail in row["attempt_details"]]
        known_costs = [detail["cost"] for detail in details if detail["cost"] is not None]
        scores.append({
            "method": method,
            "department_correct": correct_department,
            "full_correct": correct_full,
            "failures": len(group) - len(successes),
            "attempted": len(attempted),
            "average_total_seconds": (
                sum(row["elapsed_seconds"] for row in attempted) / len(attempted)
                if attempted else None
            ),
            "first_successes": len(first_success),
            "average_response_seconds": (
                sum(row["attempt_details"][0]["attempt_seconds"] for row in first_success)
                / len(first_success) if first_success else None
            ),
            "api_attempts": len(details) if method in ("hosted", "jev", "mercury") else None,
            "reported_cost": sum(known_costs) if method in ("hosted", "jev", "mercury") else 0,
            "cost_known": len(known_costs),
        })

    local_details = [
        detail for row in by_method["local"] for detail in row["attempt_details"]
    ]
    loading = [d["loading_seconds"] for d in local_details if d["loading_seconds"] is not None]
    return scores, (sum(loading), len(loading), len(local_details))


def print_table(rows, *, eval_ids=None, labels_path=LABELS_PATH):
    """Show percentages, seconds with sample sizes, and reported costs."""
    scores, (loading_seconds, loading_known, local_attempts) = score(
        rows, eval_ids=eval_ids, labels_path=labels_path
    )
    print(
        "Method | Department accuracy | Full-answer accuracy | Failures | "
        "Avg total seconds (attempted) | Avg response seconds (first success) | "
        "Hosted API attempts | Reported cost USD"
    )
    print("--- | --- | --- | --- | --- | --- | --- | ---")
    for item in scores:
        total = item["average_total_seconds"]
        response = item["average_response_seconds"]
        total_text = f"{total:.3f} s (n={item['attempted']})" if total is not None else "N/A (n=0)"
        response_text = (
            f"{response:.3f} s (n={item['first_successes']})"
            if response is not None else "N/A (n=0)"
        )
        attempts = item["api_attempts"]
        if attempts is None:
            api_text, cost_text = "N/A", "API charge: 0"
        else:
            api_text = str(attempts)
            if not attempts or item["cost_known"] == attempts:
                cost_text = f"{item['reported_cost']:.6f}"
            elif item["cost_known"]:
                cost_text = f"{item['reported_cost']:.6f} (partial; {item['cost_known']}/{attempts} known)"
            else:
                cost_text = f"N/A (partial; 0/{attempts} reported)"
        print(
            f"{item['method']} | {item['department_correct'] / 24:.1%} "
            f"({item['department_correct']}/24) | {item['full_correct'] / 24:.1%} "
            f"({item['full_correct']}/24) | {item['failures']} | {total_text} | "
            f"{response_text} | {api_text} | {cost_text}"
        )
    if local_attempts and loading_known:
        suffix = " (partial)" if loading_known < local_attempts else ""
        print(
            f"Total Ollama loading seconds: {loading_seconds:.3f} "
            f"({loading_known}/{local_attempts} attempts reported){suffix}"
        )
    elif local_attempts:
        print(f"Total Ollama loading seconds: N/A (0/{local_attempts} attempts reported)")
    else:
        print("Total Ollama loading seconds: N/A (0 attempts)")


def run_and_report():
    """Call only after confirming credit use and replacement of saved results."""
    rows = run_comparison()
    print("Comparison finished")
    print_table(rows)
    print(f"Saved results: {RESULTS_PATH}")
