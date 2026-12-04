"""Offline menu and single-message checks; no key or model service is needed."""

import json

import httpx

import classification
import comparison_table
import dispatcher_console
import local_model_tester
import main
import tracing_support
from classification import MODEL_IDS, Attempt, ClassificationResult
from routing_schema import Route

ROUTE = Route(department="cargo", priority="normal", needs_clarification=False)


def reader(answers):
    items = iter(answers)
    return lambda prompt: next(items)


def test_menu_repeats_and_classifies_only_selected_method(monkeypatch, capsys):
    calls = []

    def classify(method, subject, body):
        calls.append((method, subject, body))
        return ClassificationResult(method, MODEL_IDS[method], route=ROUTE,
                                    attempts=[Attempt(1, "success", 0.1)],
                                    elapsed_seconds=0.12)

    monkeypatch.setattr(dispatcher_console, "classify", classify)
    # Invalid main choice; blank subject/body; invalid method; then exit.
    main.main(read=reader(("9", "1", "  ", "Cargo records", "", "Send a manifest",
                           "7", "1", "5")))
    output = capsys.readouterr().out
    assert calls == [("rules", "Cargo records", "Send a manifest")]
    assert output.count("Spaceport Dispatcher") == 1
    assert output.count("1. Classify a message") == 3
    assert output.count("1. Rules") == 2
    assert output.count("Please choose 1 to 5") == 2
    assert "Please enter a subject" in output and "Please enter a body" in output
    assert "Selected method: Rules\nModel: N/A\nProcessing..." in output
    assert "Method: Rules\nModel: N/A\nStatus: success" in output
    assert "Department: cargo" in output and "Attempts: 1" in output
    assert "API cost USD: 0" in output and output.endswith("Goodbye!\n")


def test_hosted_error_and_partial_retry_cost(monkeypatch, capsys):
    errors = ClassificationResult("hosted", MODEL_IDS["hosted"],
                                  error="Missing configuration or response field",
                                  elapsed_seconds=0.01)
    retry = ClassificationResult(
        "hosted", MODEL_IDS["hosted"], route=ROUTE,
        attempts=[Attempt(1, "error", 0.1),
                  Attempt(2, "success", 0.2, {"cost": 0.004})],
        elapsed_seconds=2.3,
    )
    results = iter((errors, retry))
    monkeypatch.setattr(dispatcher_console, "classify", lambda *a: next(results))
    main.main(read=reader(("1", "s", "b", "3", "1", "s", "b", "3", "5")))
    output = capsys.readouterr().out
    assert "Status: error\nError: Hosted key or configuration missing" in output
    assert "Reported cost USD: N/A" in output
    assert "Status: success" in output and "Attempts: 2" in output
    assert "Reported cost USD: 0.004000 (partial; 1/2 reported)" in output


def test_rejected_and_exhausted_hosted_keys_have_short_errors(capsys):
    for reason in ("HTTP 401", "HTTP 402"):
        result = ClassificationResult("hosted", MODEL_IDS["hosted"], error=reason,
                                      attempts=[Attempt(1, "error", 0.1, error=reason)],
                                      elapsed_seconds=0.1)
        dispatcher_console.print_single_result(result, "Chat")
    output = capsys.readouterr().out
    assert "Error: Hosted key rejected or access denied (HTTP 401)" in output
    assert "Error: Shared hosted balance exhausted (HTTP 402)" in output


def test_local_hit_and_unavailable_and_decision_review(capsys):
    hit = ClassificationResult("local", MODEL_IDS["local"], route=ROUTE,
                               cache_hit=True, elapsed_seconds=0.002)
    dispatcher_console.print_single_result(hit, "Local")
    unavailable = ClassificationResult("local", MODEL_IDS["local"], route=ROUTE,
                                       cache_unavailable=True,
                                       attempts=[Attempt(1, "success", 0.2)],
                                       elapsed_seconds=0.2)
    dispatcher_console.print_single_result(unavailable, "Local")
    decision = ClassificationResult("jev", MODEL_IDS["jev"], route=ROUTE,
                                    department_probability=0.45,
                                    attempts=[Attempt(1, "success", 0.3)],
                                    elapsed_seconds=0.3)
    dispatcher_console.print_single_result(decision, "Jev")
    output = capsys.readouterr().out
    assert "Attempts: 0" in output and "cache_hit=True" in output
    assert "Cache: unavailable" in output
    assert "Department probability: 0.45" in output
    assert "Needs human review: true" in output


def test_comparison_requires_valid_confirmation_before_calls(monkeypatch, capsys):
    calls = []
    prompts = []
    choices = reader(("2", "maybe", "n", "2", "Y", "5"))

    def ask(prompt):
        prompts.append(prompt)
        return choices(prompt)

    monkeypatch.setattr(comparison_table, "run_and_report", lambda: calls.append(1))
    main.main(read=ask)
    output = capsys.readouterr().out
    assert calls == [1]
    assert prompts.count("Continue? (y/n): ") == 3
    assert output.count("This runs 24 messages with each of 5 methods") == 2
    assert "Continuing will replace results/comparison.jsonl" in output
    assert "Cancelled" in output
    assert output.count("1. Classify a message") == 3


def test_show_saved_is_read_only_and_handles_missing_or_invalid(monkeypatch, capsys):
    calls = []

    def saved():
        calls.append("read")
        if len(calls) == 1:
            raise FileNotFoundError("no file")
        if len(calls) == 2:
            raise ValueError("bad JSONL")
        return ["saved row"]

    monkeypatch.setattr(comparison_table, "read_saved", saved)
    monkeypatch.setattr(comparison_table, "score", lambda rows: calls.append("score"))
    monkeypatch.setattr(comparison_table, "print_table", lambda rows: calls.append("table"))
    monkeypatch.setattr(comparison_table, "run_and_report", lambda: (_ for _ in ()).throw(
        AssertionError("No paid calls from option 3")
    ))
    main.main(read=reader(("3", "3", "3", "5")))
    output = capsys.readouterr().out
    assert calls == ["read", "read", "read", "score", "table"]
    assert "No saved comparison yet." in output
    assert "Cannot read saved comparison: bad JSONL" in output
    assert "Loaded results: results/comparison.jsonl" in output


def test_cache_menu_handles_missing_services_without_hosted_calls(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(main, "run_two_passes", lambda: calls.append("local passes"))
    monkeypatch.setattr(comparison_table, "run_and_report", lambda: (_ for _ in ()).throw(
        AssertionError("No hosted work in cache option")
    ))
    monkeypatch.setattr(main, "_local_ready", lambda: False)
    main.main(read=reader(("4", "5")))
    assert calls == []
    assert "Local model unavailable. Start Ollama" in capsys.readouterr().out
    monkeypatch.setattr(main, "_local_ready", lambda: True)
    monkeypatch.setattr(main, "_redis_ready", lambda: False)
    main.main(read=reader(("4", "5")))
    output = capsys.readouterr().out
    assert calls == ["local passes"]
    assert "Cache unavailable; using Ollama without caching" in output


def test_tracing_failure_does_not_stop_classification(monkeypatch, capsys):
    import respan

    monkeypatch.setenv("RESPAN_API_KEY", "test-only")
    monkeypatch.setattr(tracing_support, "_initialized", False)
    monkeypatch.setattr(tracing_support, "_tracer", None)
    monkeypatch.setattr(respan, "Respan", lambda: (_ for _ in ()).throw(
        RuntimeError("tracer offline")
    ))
    assert tracing_support.traced_call(lambda: "classified") == "classified"
    assert "Tracing unavailable; classification will continue." in capsys.readouterr().out


def test_tracing_is_initialized_once_per_run(monkeypatch):
    import respan

    created, flushed = [], []

    class FakeTracer:
        def __init__(self):
            created.append(1)

        def flush(self):
            flushed.append(1)

    monkeypatch.setenv("RESPAN_API_KEY", "test-only")
    monkeypatch.setattr(tracing_support, "_initialized", False)
    monkeypatch.setattr(tracing_support, "_tracer", None)
    monkeypatch.setattr(respan, "Respan", FakeTracer)
    for _ in range(3):
        assert tracing_support.traced_call(lambda: "classified") == "classified"
    assert created == [1]
    assert flushed == [1, 1, 1]


def test_jev_does_not_initialize_openai_tracing(monkeypatch, capsys):
    monkeypatch.setattr(dispatcher_console, "traced_call", lambda action: (_ for _ in ()).throw(
        AssertionError("Jev does not use the OpenAI SDK")
    ))
    monkeypatch.setattr(dispatcher_console, "classify", lambda method, subject, body:
                        ClassificationResult(method, MODEL_IDS[method], route=ROUTE,
                                             department_probability=0.98,
                                             attempts=[Attempt(1, "success", 0.2)],
                                             elapsed_seconds=0.2))
    dispatcher_console.classify_one(read=reader(("s", "b", "4")))
    assert "Department probability: 0.98" in capsys.readouterr().out


def test_invalid_answer_and_two_attempt_limit(monkeypatch):
    calls = []

    def invalid():
        calls.append(1)
        raise classification.InvalidAnswer({})

    monkeypatch.setattr(classification, "_prepare", lambda *a: invalid)
    bad = classification.classify("hosted", "s", "b")
    assert bad.error == "Invalid model answer"
    assert len(bad.attempts) == len(calls) == 1

    def retry():
        calls.append(1)
        raise httpx.TimeoutException("timeout")

    monkeypatch.setattr(classification, "_prepare", lambda *a: retry)
    monkeypatch.setattr(classification.time, "sleep", lambda *a: None)
    failed = classification.classify("hosted", "s", "b")
    assert failed.error == "Request timed out"
    assert len(failed.attempts) == 2 and len(calls) == 3


def test_local_cache_hit_does_not_call_model(monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")
    class Cached:
        def get(self, key):
            return ROUTE.model_dump_json()

    monkeypatch.setattr(local_model_tester, "_redis_client", lambda: Cached())
    monkeypatch.setattr(local_model_tester.httpx, "post", lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("No Ollama call on a hit")
    ))
    result = classification.classify("local", "s", "b")
    assert result.cache_hit and result.route == ROUTE and result.attempts == []


def test_failed_and_skipped_rows_score_as_wrong(tmp_path):
    ids = [f"sample-{n:03d}" for n in range(24)]
    labels = tmp_path / "labels.jsonl"
    labels.write_text("".join(json.dumps({"id": message_id, **ROUTE.model_dump()}) + "\n"
                              for message_id in ids), encoding="utf-8")
    rows = []
    for message_id in ids:
        for method in comparison_table.METHODS:
            skipped = method == "mercury"
            failed = method == "hosted" and message_id == ids[0]
            rows.append({
                "id": message_id, "method": method,
                "model_id": None if method == "rules" else MODEL_IDS[method],
                "status": "skipped" if skipped else "error" if failed else "success",
                "prediction": None if skipped or failed else ROUTE.model_dump(),
                "error": "Unavailable" if skipped else "Invalid model answer" if failed else None,
                "attempts": 0 if skipped else 1,
                "elapsed_seconds": None if skipped else 0.2,
                "attempt_details": [] if skipped else [{
                    "status": "error" if failed else "success", "attempt_seconds": 0.1,
                    "usage": None, "cost": None, "loading_seconds": None, "error": None,
                }],
            })
    scores, _ = comparison_table.score(rows, eval_ids=ids, labels_path=labels)
    by_method = {item["method"]: item for item in scores}
    assert by_method["hosted"]["full_correct"] == 23
    assert by_method["hosted"]["failures"] == 1
    assert by_method["mercury"]["full_correct"] == 0
    assert by_method["mercury"]["failures"] == 24
    assert by_method["mercury"]["average_total_seconds"] is None
