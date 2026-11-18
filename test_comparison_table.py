"""Offline Stage 1B tests using synthetic IDs, not evaluation answers."""

import json

import pytest

import comparison_table

IDS = [f"sample-{n:03d}" for n in range(1, 25)]
PREDICTION = {"department": "cargo", "priority": "normal", "needs_clarification": False}


def example_rows():
    rows = []
    for message_id in IDS:
        for method in comparison_table.METHODS:
            rows.append({
                "id": message_id,
                "method": method,
                "model_id": None if method == "rules" else f"{method}-model",
                "status": "success",
                "prediction": dict(PREDICTION),
                "error": None,
                "attempts": 1,
                "elapsed_seconds": 0.6,
                "attempt_details": [{
                    "status": "success", "attempt_seconds": 0.5,
                    "usage": {"tokens": 1},
                    "cost": 0.01 if method in ("hosted", "jev", "mercury") else None,
                    "loading_seconds": 0.1 if method == "local" else None,
                    "error": None,
                }],
            })
    return rows


def labels_file(tmp_path):
    path = tmp_path / "labels.jsonl"
    path.write_text("".join(json.dumps({"id": message_id, **PREDICTION}) + "\n"
                            for message_id in reversed(IDS)), encoding="utf-8")
    return path


def test_score_joins_by_id_and_counts_retries_failures_and_partial_cost(tmp_path, capsys):
    rows = example_rows()
    # Wrong but valid answers remain in first-attempt response speed.
    rows[0]["prediction"]["department"] = "docking"
    # A successful retry counts for accuracy and total time, not response speed.
    rows[2]["attempts"] = 2
    rows[2]["elapsed_seconds"] = 2.7
    rows[2]["attempt_details"].insert(0, {
        "status": "error", "attempt_seconds": 0.2, "usage": None,
        "cost": None, "loading_seconds": None, "error": "HTTP 503",
    })
    rows[7].update(status="error", prediction=None, error="Invalid model answer")
    rows[7]["attempt_details"][0]["status"] = "error"
    rows[12].update(status="skipped", prediction=None, error="Shared balance exhausted",
                    attempts=0, elapsed_seconds=None, attempt_details=[])
    for row in rows:
        if row["method"] == "jev":
            row.update(status="skipped", prediction=None, error="Unavailable", attempts=0,
                       elapsed_seconds=None, attempt_details=[])
    scores, loading = comparison_table.score(rows, eval_ids=IDS, labels_path=labels_file(tmp_path))
    by_method = {item["method"]: item for item in scores}
    assert by_method["rules"]["department_correct"] == 23
    assert by_method["rules"]["full_correct"] == 23
    assert by_method["rules"]["first_successes"] == 24  # Includes a wrong answer.
    chat = by_method["hosted"]
    assert chat["department_correct"] == chat["full_correct"] == 22
    assert chat["failures"] == 2 and chat["attempted"] == 23
    assert chat["first_successes"] == 21
    assert chat["api_attempts"] == 24 and chat["cost_known"] == 23
    assert chat["reported_cost"] == pytest.approx(0.23)
    assert chat["average_total_seconds"] == pytest.approx((21 * 0.6 + 2.7 + 0.6) / 23)
    assert by_method["jev"]["average_total_seconds"] is None
    assert by_method["jev"]["average_response_seconds"] is None
    assert loading == (pytest.approx(2.4), 24, 24)
    comparison_table.print_table(rows, eval_ids=IDS, labels_path=labels_file(tmp_path))
    output = capsys.readouterr().out
    assert "95.8% (23/24)" in output
    assert "partial; 23/24 known" in output
    assert "N/A (n=0)" in output
    assert "Total Ollama loading seconds: 2.400" in output


def test_saved_reader_rejects_duplicates_missing_and_invalid_predictions(tmp_path):
    rows = example_rows()
    path = tmp_path / "comparison.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    assert comparison_table.read_saved(path, eval_ids=IDS) == rows
    rows[1]["prediction"]["department"] = "not a department"
    with pytest.raises(ValueError):
        comparison_table.validate_rows(rows, IDS)
    rows = example_rows()
    rows[1] = rows[0]
    with pytest.raises(ValueError, match="duplicate"):
        comparison_table.validate_rows(rows, IDS)
    with pytest.raises(ValueError, match="120"):
        comparison_table.validate_rows(rows[:-1], IDS)
