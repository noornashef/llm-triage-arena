"""Try both course decision models on one development message.

Run from the project root:
    uv run --env-file .env python decision_model_tester.py
"""

import copy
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


def main():
    models = json.loads(
        (HERE / "course_models.json").read_text(encoding="utf-8")
    )["decision_models"]
    request = json.loads(
        (HERE / "decision_request.example.json").read_text(encoding="utf-8")
    )
    message = load_message()

    for model_id in models:
        payload = copy.deepcopy(request)
        payload["model"] = model_id
        payload["state"]["subject"] = message["subject"]
        payload["state"]["body"] = message["body"]
        # Keep the example's questions block as the routing policy.
        # Keep both course model IDs as requested. On Nov 17, 2026,
        # OpenRouter returned 404 ("No endpoints found") for
        # inception/mercury-decide. An Inception statement quoted at
        # https://news.ycombinator.com/item?id=50470335 says Mercury models
        # ceased being available through OpenRouter from Nov 8, 2026.
        # Do not substitute chat/completions for the decisions endpoint.

        result = httpx.post(
            URL,
            headers={
                "Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"
            },
            json=payload,
            timeout=60,
        )
        try:
            result.raise_for_status()
        except httpx.HTTPStatusError as exc:
            if (
                model_id == "inception/mercury-decide"
                and exc.response.status_code == 404
                and exc.response.json().get("error", {}).get("message")
                == "No endpoints found for inception/mercury-decide."
            ):
                print(f"Model: {model_id}")
                print("Unavailable: OpenRouter has no endpoint for this model.")
                raise SystemExit(2) from None
            raise
        route, probability = validate_answer(result.json())

        print(f"Model: {model_id}")
        print(f"Department: {route.department}")
        print(f"Priority: {route.priority}")
        print(f"Needs clarification: {str(route.needs_clarification).lower()}")
        print(f"Department probability: {probability}")
        if needs_human_review(route, probability):
            print("Needs human review")
        print()


if __name__ == "__main__":
    main()
