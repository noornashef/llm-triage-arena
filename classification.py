"""Shared timing, retry, caching, display, and result storage."""

import json
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import httpx
from openai import APIError, APIStatusError, APITimeoutError

from routing_schema import Route

MODELS = json.loads(
    Path(__file__).with_name("models.json").read_text(encoding="utf-8")
)
MODEL_IDS = {
    "rules": "N/A",
    "local": MODELS["ollama_model"],
    "hosted": MODELS["hosted_chat_model"],
    "jev": MODELS["decision_models"][0],
    "mercury": MODELS["decision_models"][1],
}


class InvalidAnswer(ValueError):
    """A response arrived, but its prediction failed validation."""

    def __init__(self, metadata):
        super().__init__("Invalid model answer")
        self.metadata = metadata


@dataclass
class Attempt:
    number: int
    status: str
    attempt_seconds: float
    metadata: dict = field(default_factory=dict)
    error: str | None = None


@dataclass
class ClassificationResult:
    method: str
    model_id: str
    message_id: str | None = None
    route: Route | None = None
    usage: dict | None = None
    cost: object = None
    loading_seconds: float | None = None
    department_probability: float | None = None
    attempts: list[Attempt] = field(default_factory=list)
    elapsed_seconds: float = 0.0
    cache_hit: bool = False
    cache_unavailable: bool = False
    error: str | None = None


def _prepare(method, subject, body, local_cache=True):
    """Prepare without making a request; the returned function makes one attempt."""
    if method == "rules":
        from rules import classify_rules

        return lambda: classify_rules(subject, body)
    if method == "local":
        from local_model_tester import prepare_local

        return prepare_local(subject, body, use_cache=local_cache)
    if method == "hosted":
        from hosted_model_tester import prepare_hosted

        return prepare_hosted(subject, body)
    if method in ("jev", "mercury"):
        from decision_model_tester import prepare_decision

        return prepare_decision(MODEL_IDS[method], subject, body)
    raise ValueError(f"Unknown method: {method}")


def _reason_and_retry(error):
    # Check the HTTP status first; rejected keys and balances are not retried.
    if isinstance(error, (httpx.HTTPStatusError, APIStatusError)):
        status = error.response.status_code
        return f"HTTP {status}", status == 429 or 500 <= status <= 599
    if isinstance(error, (httpx.TimeoutException, APITimeoutError)):
        return "Request timed out", True
    if isinstance(error, InvalidAnswer):
        return "Invalid model answer", False
    if isinstance(error, (httpx.HTTPError, APIError)):
        return "Request failed", False
    if isinstance(error, KeyError):
        return "Missing configuration or response field", False
    return "Classification failed", False


def _print_attempt(result, attempt):
    label = f"Timing | method={result.method} | model={result.model_id}"
    if result.message_id is not None:
        label += f" | id={result.message_id}"
    print(label)
    print(
        f"Attempt: {attempt.number} | Status: {attempt.status} "
        f"| Seconds: {attempt.attempt_seconds:.3f}"
    )


def classify(method, subject, body, *, message_id=None, cache=None, local_cache=True):
    """Return a result even when a request or prediction fails."""
    if method not in MODEL_IDS:
        raise ValueError(f"Unknown method: {method}")

    result = ClassificationResult(method, MODEL_IDS[method], message_id)
    key = (method, result.model_id, subject, body)
    started = time.perf_counter()  # Before cache lookup or first attempt.

    if cache is not None and key in cache:
        result = replace(cache[key], message_id=message_id, attempts=[], cache_hit=True)
        result.elapsed_seconds = time.perf_counter() - started
        return result

    try:
        # Preserve the usual three-argument path for every existing caller.
        request = (
            _prepare(method, subject, body, False)
            if method == "local" and not local_cache
            else _prepare(method, subject, body)
        )
    except (KeyError, ValueError) as error:
        result.error, _ = _reason_and_retry(error)
        result.elapsed_seconds = time.perf_counter() - started
        return result

    for number in (1, 2):
        attempt_started = time.perf_counter()  # Immediately before the attempt.
        try:
            route, metadata = request()
        except Exception as error:  # noqa: BLE001 - one failed message must not stop a batch
            attempt_seconds = getattr(
                error, "request_seconds", time.perf_counter() - attempt_started
            )
            attempt_metadata = {}
            if isinstance(error, InvalidAnswer):
                attempt_seconds = error.metadata.get("request_seconds", attempt_seconds)
                metadata = error.metadata
                attempt_metadata = dict(metadata)
                result.usage = metadata.get("usage")
                result.cost = metadata.get("cost")
                result.loading_seconds = metadata.get("loading_seconds")
                result.department_probability = metadata.get("department_probability")
                result.cache_unavailable = metadata.get("cache_unavailable", False)
            reason, retryable = _reason_and_retry(error)
            attempt = Attempt(number, "error", attempt_seconds, attempt_metadata, reason)
            result.attempts.append(attempt)
            _print_attempt(result, attempt)

            if retryable and number == 1:
                print(f"{reason}. Retrying once in 2 seconds.")
                time.sleep(2)
                continue

            result.error = reason
            break
        else:
            # Local requests report their own Ollama-only time, excluding Redis.
            attempt_seconds = metadata.get(
                "request_seconds", time.perf_counter() - attempt_started
            )
            result.route = route
            if metadata.get("cache_hit"):
                result.cache_hit = True
                break
            result.cache_unavailable = metadata.get("cache_unavailable", False)
            result.usage = metadata.get("usage")
            result.cost = metadata.get("cost")
            result.loading_seconds = metadata.get("loading_seconds")
            result.department_probability = metadata.get("department_probability")
            attempt = Attempt(number, "success", attempt_seconds, dict(metadata))
            result.attempts.append(attempt)
            _print_attempt(result, attempt)
            break

    result.elapsed_seconds = time.perf_counter() - started
    if cache is not None and result.route is not None:
        cache[key] = replace(result)
    return result


def display_result(result):
    """Reusable terminal display; a later menu can call this unchanged."""
    print(
        f"Method: {result.method} | Model: {result.model_id} "
        f"| Elapsed: {result.elapsed_seconds:.3f} seconds "
        f"| cache_hit={result.cache_hit}"
    )
    if result.error:
        print(f"Status: error | Reason: {result.error}")
        return

    print(f"Department: {result.route.department}")
    print(f"Priority: {result.route.priority}")
    print(f"Needs clarification: {str(result.route.needs_clarification).lower()}")
    print(f"Usage: {result.usage}")
    print(f"Cost: {result.cost}")
    print(f"Loading seconds: {result.loading_seconds}")
    print(f"Department probability: {result.department_probability}")


def save_result(result, path="results/classifications.jsonl"):
    """Append full-precision values; rounding is only for terminal output."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    data = asdict(result)
    data["route"] = result.route.model_dump(mode="json") if result.route else None
    with destination.open("a", encoding="utf-8") as file:
        file.write(json.dumps(data) + "\n")
