"""Offline checks for the shared five-method interface; no API credit is used."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import httpx2
import pytest
from openai import APIStatusError, APITimeoutError

import classification
import decision_model_tester
import hosted_model_tester
import local_model_tester
from routing_schema import Route

ROUTE = Route(department="docking", priority="normal", needs_clarification=False)
DECISION_RESPONSE = json.loads(
    Path(__file__).with_name("decision_response.example.json").read_text(
        encoding="utf-8"
    )
)


@pytest.fixture(autouse=True)
def disable_real_redis_for_existing_http_mocks(monkeypatch):
    """Keep mocked HTTP tests independent of persistent local cache entries."""
    monkeypatch.setattr(local_model_tester, "_redis_client", lambda: None)


def fake_http_response(data):
    return httpx.Response(
        200, json=data, request=httpx.Request("POST", "https://example.test/api")
    )


@pytest.mark.parametrize("method", ["rules", "local", "hosted", "jev", "mercury"])
def test_five_methods_share_validated_result_and_timing(monkeypatch, capsys, method):
    monkeypatch.setattr(classification, "_prepare", lambda *args: lambda: (ROUTE, {}))
    result = classification.classify(method, "subject", "body", message_id="dev-001")

    assert result.route == ROUTE
    assert result.model_id == classification.MODEL_IDS[method]
    assert result.usage is None and result.cost is None
    assert len(result.attempts) == 1
    assert result.attempts[0].status == "success"
    assert result.attempts[0].attempt_seconds >= 0
    assert result.elapsed_seconds >= result.attempts[0].attempt_seconds
    output = capsys.readouterr().out
    assert f"method={method} | model={result.model_id} | id=dev-001" in output
    assert "Attempt: 1 | Status: success | Seconds: " in output


def test_actual_rules_have_one_attempt_and_no_model_request(monkeypatch):
    monkeypatch.setattr(httpx, "post", lambda *a, **k: pytest.fail("API call"))
    result = classification.classify("rules", "Berth request", "Reserve a slot")
    assert result.route.department == "docking"
    assert result.model_id == "N/A"
    assert len(result.attempts) == 1


def test_retry_timing_wait_and_cache_hit(monkeypatch, capsys):
    clock = iter((0.0, 0.0, 0.3, 2.3, 2.75, 2.75, 10.0, 10.001))
    monkeypatch.setattr(classification.time, "perf_counter", lambda: next(clock))
    waits = []
    monkeypatch.setattr(classification.time, "sleep", waits.append)
    calls = []

    def request():
        calls.append(1)
        if len(calls) == 1:
            raise httpx.TimeoutException("timed out")
        return ROUTE, {"usage": {"cost": 0.02}, "cost": 0.02}

    monkeypatch.setattr(classification, "_prepare", lambda *args: request)
    cache = {}
    result = classification.classify("hosted", "s", "b", cache=cache)
    hit = classification.classify("hosted", "s", "b", cache=cache)

    assert waits == [2]
    assert len(calls) == 2
    assert [(a.status, a.attempt_seconds) for a in result.attempts] == [
        ("error", 0.3), ("success", 0.4500000000000002)
    ]
    assert result.elapsed_seconds == 2.75
    assert result.cost == 0.02
    assert hit.route == ROUTE and hit.cache_hit
    assert hit.attempts == [] and hit.elapsed_seconds == pytest.approx(0.001)
    output = capsys.readouterr().out
    assert "Retrying once in 2 seconds." in output
    assert "Seconds: 0.300" in output
    assert "Seconds: 0.450" in output
    classification.display_result(hit)
    assert "cache_hit=True" in capsys.readouterr().out


def httpx_status(status):
    response = httpx.Response(
        status, request=httpx.Request("POST", "https://example.test/api")
    )
    return httpx.HTTPStatusError("failure", request=response.request, response=response)


def sdk_status(status):
    response = httpx2.Response(
        status, request=httpx2.Request("POST", "https://example.test/api")
    )
    return APIStatusError("failure", response=response, body=None)


@pytest.mark.parametrize(
    "error,retry",
    [
        (httpx.TimeoutException("timeout"), True),
        (APITimeoutError(request=httpx2.Request("POST", "https://example.test")), True),
        *[(factory(status), status == 429 or status >= 500)
          for factory in (httpx_status, sdk_status)
          for status in (401, 402, 403, 404, 429, 500, 503)],
    ],
)
def test_both_libraries_retry_only_timeouts_429_and_5xx(monkeypatch, error, retry):
    calls = []
    waits = []
    monkeypatch.setattr(classification.time, "sleep", waits.append)

    def request():
        calls.append(1)
        raise error

    monkeypatch.setattr(classification, "_prepare", lambda *args: request)
    result = classification.classify("jev", "s", "b")
    assert result.route is None
    assert result.error is not None
    assert len(calls) == (2 if retry else 1)
    assert len(result.attempts) == len(calls)
    assert all(attempt.status == "error" for attempt in result.attempts)
    assert waits == ([2] if retry else [])


def test_failed_item_does_not_stop_batch_or_print_prediction(monkeypatch, capsys):
    def prepare(method, subject, body):
        if subject == "bad":
            return lambda: (_ for _ in ()).throw(
                classification.InvalidAnswer({"usage": {"cost": 0.04}, "cost": 0.04})
            )
        return lambda: (ROUTE, {})

    monkeypatch.setattr(classification, "_prepare", prepare)
    results = [classification.classify("hosted", s, "body") for s in ("bad", "good")]
    classification.display_result(results[0])
    output = capsys.readouterr().out
    assert results[0].route is None and results[0].cost == 0.04
    assert len(results[0].attempts) == 1
    assert results[0].attempts[0].metadata["usage"] == {"cost": 0.04}
    assert results[0].attempts[0].error == "Invalid model answer"
    assert results[1].route == ROUTE
    assert "Status: error | Reason: Invalid model answer" in output
    assert "Department:" not in output


def test_save_result_preserves_precision_and_failure_metadata(tmp_path):
    result = classification.ClassificationResult(
        "hosted", "example/model", usage={"cost": 0.04}, cost=0.04,
        attempts=[classification.Attempt(1, "error", 0.123456789)],
        elapsed_seconds=0.987654321, error="Invalid model answer",
    )
    path = tmp_path / "results.jsonl"
    classification.save_result(result, path)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["attempts"][0]["attempt_seconds"] == 0.123456789
    assert saved["elapsed_seconds"] == 0.987654321
    assert saved["usage"]["cost"] == saved["cost"] == 0.04
    assert saved["route"] is None


def test_local_metadata_survives_invalid_prediction(monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")
    monkeypatch.setattr(local_model_tester.httpx, "post", lambda *a, **k:
                        fake_http_response({"load_duration": 1_500_000_000,
                                            "eval_count": 12,
                                            "message": {"content": '{"department": "bad"}'}}))
    result = classification.classify("local", "s", "b")
    assert result.error == "Invalid model answer"
    assert result.loading_seconds == 1.5
    assert result.usage == {"eval_count": 12}
    assert result.cost is None


def test_local_method_returns_route_and_metadata(monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")
    monkeypatch.setattr(local_model_tester.httpx, "post", lambda *a, **k:
                        fake_http_response({"load_duration": 500_000_000,
                                            "message": {"content": ROUTE.model_dump_json()}}))
    route, metadata = local_model_tester.classify_local("s", "b")
    assert route == ROUTE
    assert metadata["loading_seconds"] == 0.5
    assert metadata["cost"] is None


def test_invalid_json_does_not_retry(monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")
    calls = []

    def post(*args, **kwargs):
        calls.append(1)
        return fake_http_response({
            "load_duration": 250_000_000,
            "message": {"content": "not JSON"},
        })

    monkeypatch.setattr(local_model_tester.httpx, "post", post)
    result = classification.classify("local", "s", "b")
    assert result.error == "Invalid model answer"
    assert result.loading_seconds == 0.25
    assert len(calls) == len(result.attempts) == 1


def test_hosted_usage_dump_and_cost_before_validation(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "fake-test-key")
    modes = []

    class Usage:
        def model_dump(self, *, mode):
            modes.append(mode)
            return {"prompt_tokens": 4, "cost": 0.01}

    response = SimpleNamespace(
        usage=Usage(),
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"department": "bad"}'))],
    )
    created = []

    class FakeOpenAI:
        def __init__(self, **kwargs):
            created.append(kwargs)
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=lambda **kw: response)
            )

    monkeypatch.setattr(hosted_model_tester, "OpenAI", FakeOpenAI)
    assert created == []  # Importing the module did not create a hosted client.
    result = classification.classify("hosted", "s", "b")
    assert result.error == "Invalid model answer"
    assert result.usage == {"prompt_tokens": 4, "cost": 0.01}
    assert result.cost == 0.01
    assert modes == ["json"]
    assert created[0]["max_retries"] == 0


def test_hosted_method_returns_route_without_usage(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "fake-test-key")
    response = SimpleNamespace(
        usage=None,
        choices=[SimpleNamespace(message=SimpleNamespace(content=ROUTE.model_dump_json()))],
    )

    class FakeOpenAI:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=lambda **kw: response)
            )

    monkeypatch.setattr(hosted_model_tester, "OpenAI", FakeOpenAI)
    route, metadata = hosted_model_tester.classify_hosted("s", "b")
    assert route == ROUTE
    assert metadata["usage"] is None and metadata["cost"] is None


@pytest.mark.parametrize("method", ["jev", "mercury"])
def test_decision_metadata_survives_invalid_choice(monkeypatch, method):
    monkeypatch.setenv("OPENROUTER_API_KEY", "fake-test-key")
    data = copy.deepcopy(DECISION_RESPONSE)
    data["usage"] = {"cost": 0.03, "input_tokens": 5}
    data["answers"]["department"]["choice"] = "invalid"
    data["answers"]["department"]["probabilities"]["invalid"] = 0.91
    calls = []

    def post(url, **kwargs):
        calls.append((url, kwargs["json"]["model"]))
        return fake_http_response(data)

    monkeypatch.setattr(decision_model_tester.httpx, "post", post)
    result = classification.classify(method, "s", "b")
    assert result.error == "Invalid model answer"
    assert result.usage == data["usage"] and result.cost == 0.03
    assert result.department_probability == 0.91
    assert calls == [(decision_model_tester.URL, classification.MODEL_IDS[method])]


@pytest.mark.parametrize(
    "method", [decision_model_tester.classify_jev, decision_model_tester.classify_mercury]
)
def test_decision_method_returns_route_and_probability(monkeypatch, method):
    monkeypatch.setenv("OPENROUTER_API_KEY", "fake-test-key")
    monkeypatch.setattr(decision_model_tester.httpx, "post", lambda *a, **k:
                        fake_http_response(DECISION_RESPONSE))
    route, metadata = method("s", "b")
    assert route == ROUTE
    assert metadata["department_probability"] == 0.88
    assert metadata["cost"] is None


def test_local_attempt_time_excludes_redis(monkeypatch):
    """A local attempt reports only the Ollama request time, not cache work."""

    def request():
        return ROUTE, {"request_seconds": 0.25, "cache_unavailable": False}

    monkeypatch.setattr(classification, "_prepare", lambda *args: request)
    result = classification.classify("local", "s", "b")

    assert result.attempts[0].attempt_seconds == 0.25
