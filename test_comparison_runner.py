"""Offline Stage 1A checks; no evaluation messages or paid APIs are used."""

import json

import comparison_runner
from classification import Attempt, ClassificationResult
from routing_schema import Route


def fake_messages():
    return [
        {"id": f"sample-{number:03d}", "subject": "Sample", "body": "Test"}
        for number in range(1, 25)
    ]


def test_sequential_runner_retains_all_rows_and_skips_only_later_hosted(monkeypatch, tmp_path, capsys):
    calls = []
    route = Route(department="docking", priority="normal", needs_clarification=False)

    def classify(method, subject, body, *, message_id, local_cache):
        assert local_cache is False
        calls.append((message_id, method))
        model = comparison_runner.MODEL_IDS[method]
        attempts = [Attempt(1, "success", 0.25, {
            "usage": {"eval_count": 3}, "cost": 0.01,
            "loading_seconds": 0.1 if method == "local" else None,
        })]
        if method == "mercury" and message_id == "sample-001":
            attempts = [Attempt(1, "error", 0.2, error="HTTP 404")]
            return ClassificationResult(method, model, message_id, attempts=attempts,
                                        elapsed_seconds=0.21, error="HTTP 404")
        return ClassificationResult(method, model, message_id, route=route,
                                    attempts=attempts, elapsed_seconds=0.3)

    monkeypatch.setattr(comparison_runner, "classify", classify)
    path = tmp_path / "comparison.jsonl"
    rows = comparison_runner.run_comparison(messages=fake_messages(), output=path)
    saved = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows == saved and len(rows) == 120
    assert calls[:5] == [("sample-001", method) for method in comparison_runner.METHODS]
    assert len(calls) == 97  # 120 slots minus 23 later Mercury skips.
    assert rows[0]["model_id"] is None
    assert rows[1]["attempt_details"][0]["loading_seconds"] == 0.1
    assert rows[4]["status"] == "error" and rows[4]["attempts"] == 1
    assert rows[9]["status"] == "skipped" and rows[9]["elapsed_seconds"] is None
    assert rows[9]["attempt_details"] == []
    assert rows[8]["status"] == "success"  # Jev remains available.
    assert "Classifying | method=rules | id=sample-001 | 1/24" in capsys.readouterr().out


def test_shared_balance_skips_only_later_hosted_rows(monkeypatch, tmp_path):
    calls = []

    def classify(method, subject, body, *, message_id, local_cache):
        calls.append((message_id, method))
        if method == "hosted" and message_id == "sample-001":
            return ClassificationResult(method, "chat-model", message_id,
                                        attempts=[Attempt(1, "error", 0.2, error="HTTP 402")],
                                        elapsed_seconds=0.2, error="HTTP 402")
        route = Route(department="cargo", priority="normal", needs_clarification=False)
        return ClassificationResult(method, "model", message_id, route=route,
                                    attempts=[Attempt(1, "success", 0.1)], elapsed_seconds=0.1)

    monkeypatch.setattr(comparison_runner, "classify", classify)
    rows = comparison_runner.run_comparison(
        messages=fake_messages(), output=tmp_path / "comparison.jsonl"
    )
    assert len(rows) == 120 and len(calls) == 49  # 24 rules + 24 local + first chat.
    assert all(row["status"] == "skipped" for row in rows[3::5])
    assert all(row["status"] == "skipped" for row in rows[4::5])
    assert rows[7]["status"] == "skipped"  # Later chat row.


def test_local_cache_can_be_disabled_without_redis_access(monkeypatch):
    import classification
    import local_model_tester

    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")
    monkeypatch.setattr(local_model_tester, "_redis_client", lambda: (_ for _ in ()).throw(
        AssertionError("Redis should not be accessed")
    ))
    route = Route(department="cargo", priority="normal", needs_clarification=False)

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": route.model_dump_json()}}

    monkeypatch.setattr(local_model_tester.httpx, "post", lambda *a, **kw: Response())
    result = classification.classify("local", "subject", "body", local_cache=False)
    assert result.route == route and not result.cache_hit and len(result.attempts) == 1
