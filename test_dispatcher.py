"""Offline menu and single-message checks; no key or model service is needed."""

import dispatcher_console
import main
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
    assert "Status: error\nError: Missing configuration or response field" in output
    assert "Reported cost USD: N/A" in output
    assert "Status: success" in output and "Attempts: 2" in output
    assert "Reported cost USD: 0.004000 (partial; 1/2 reported)" in output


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
