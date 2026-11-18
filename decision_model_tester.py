"""Try both course decision models on one development message.

Run from the project root:
    uv run --env-file .env python decision_model_tester.py
"""

import json
import math
import os
from pathlib import Path

import httpx

from routing_schema import Route

HERE = Path(__file__).parent
URL = "https://openrouter.ai/api/alpha/decisions"
MESSAGE_ID = "dev-001"


def load_message():
    with (HERE / "dev.jsonl").open(encoding="utf-8") as file:
        for line in file:
            message = json.loads(line)
            if message["id"] == MESSAGE_ID:
                return message
    raise ValueError(f"{MESSAGE_ID} not found in dev.jsonl")


def probability_number(value, field):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0 <= value <= 1
    ):
        raise ValueError(f"{field} must be a number between 0 and 1")
    return value


def validate_answer(response):
    answers = response["answers"]
    department = answers["department"]["choice"]
    priority = answers["priority"]["choice"]
    noul = probability_number(
        answers["needs_clarification"]["noul"], "noul"
    )
    probability = probability_number(
        answers["department"]["probabilities"][department],
        "chosen department probability",
    )

    route = Route.model_validate(
        {
            "department": department,
            "priority": priority,
            "needs_clarification": noul >= 0.5,
        }
    )
    return route, probability


def needs_human_review(route, probability):
    return probability < 0.8 or route.department == "unknown"


def prepare_decision(model_id, subject, body):
    """Build a decision request, retaining response metadata before validation."""
    request_data = json.loads(
        (HERE / "decision_request.example.json").read_text(encoding="utf-8")
    )
    request_data["model"] = model_id
    request_data["state"]["subject"] = subject
    request_data["state"]["body"] = body
    # Preserve the example's questions block as the routing policy.
    # Mercury may return 404: do not substitute the chat endpoint.

    def request():
        response = httpx.post(
            URL,
            headers={
                "Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"
            },
            json=request_data,
            timeout=60,
        )
        response.raise_for_status()
        data = response.json()
        usage = data.get("usage")
        metadata = {
            "usage": usage,
            "cost": usage.get("cost") if isinstance(usage, dict) else None,
            "loading_seconds": None,
            "department_probability": None,
        }
        try:
            department = data["answers"]["department"]["choice"]
            metadata["department_probability"] = data[
                "answers"
            ]["department"]["probabilities"].get(department)
            route, probability = validate_answer(data)
            metadata["department_probability"] = probability
            return route, metadata
        except (AttributeError, IndexError, KeyError, TypeError, ValueError) as error:
            from classification import InvalidAnswer

            raise InvalidAnswer(metadata) from error

    return request


def classify_jev(subject, body):
    return prepare_decision("typesafe/jev-1.14", subject, body)()


def classify_mercury(subject, body):
    return prepare_decision("inception/mercury-decide", subject, body)()


def main():
    from classification import classify, display_result, save_result

    models = json.loads(
        (HERE / "course_models.json").read_text(encoding="utf-8")
    )["decision_models"]
    message = load_message()
    for method, model_id in zip(("jev", "mercury"), models):
        print(f"ID: {message['id']}  Model: {model_id}")
        result = classify(
            method, message["subject"], message["body"], message_id=message["id"]
        )
        display_result(result)
        if result.route is not None and needs_human_review(
            result.route, result.department_probability
        ):
            print("Needs human review")
        save_result(result)


if __name__ == "__main__":
    main()
