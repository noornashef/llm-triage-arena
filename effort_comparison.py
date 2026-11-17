"""Compare low and high reasoning effort on two independent prompts.

Run:
    uv run --env-file .env python effort_comparison.py
"""

import json
import os
import time
from pathlib import Path

import httpx
from openai import APIError, OpenAI

PROMPTS = (
    (
        "A robot carries 17 boxes with 23 bolts in each box. How many bolts are "
        "there? Give the answer and one short explanation."
    ),
    (
        "A shuttle can carry at most 12 kg and at most 3 crates. Crates have "
        "these weights and values: A (5 kg, value 9), B (4 kg, value 8), "
        "C (6 kg, value 12), D (3 kg, value 7), E (2 kg, value 6). Each crate "
        "can be taken at most once. B and D cannot travel together. E can be "
        "taken only with A. Which crates give the highest total value? Give "
        "their letters, total weight, total value and one short explanation."
    ),
)


def check_balance(label):
    """Show the course key's available limit and usage without printing the key."""
    print(f"\nBalance check ({label}):", flush=True)
    try:
        response = httpx.get(
            "https://openrouter.ai/api/v1/key",
            headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"},
            timeout=20,
        )
        response.raise_for_status()
        data = response.json()["data"]
        remaining = data.get("limit_remaining")
        print(
            "Key limit remaining: "
            f"{remaining if remaining is not None else 'N/A (no key limit)'}"
        )
        print(f"Key usage: {data.get('usage', 'N/A')}")
        budget = data.get("effective_budget")
        if budget:
            print(f"Effective budget remaining: {budget.get('remaining_usd', 'N/A')}")
        if remaining is None and not budget:
            print("Account-wide balance is not available from this key check.")
    except (httpx.HTTPError, KeyError, ValueError) as exc:
        print(f"Balance check error: {exc}", flush=True)


def main():
    model_id = json.loads(
        Path(__file__).with_name("course_models.json").read_text(encoding="utf-8")
    )["reasoning_effort_model"]

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ["OPENROUTER_API_KEY"],
        max_retries=0,
        timeout=120,
    )

    check_balance("before")
    try:
        for prompt_number, (prompt, efforts) in enumerate(
            zip(PROMPTS, (("low", "high"), ("high", "low"))), start=1
        ):
            for effort in efforts:
                labels = f"Prompt {prompt_number}  Effort: {effort}  Model: {model_id}"
                print(f"\n{labels}", flush=True)
                print("Processing...", flush=True)
                messages = [{"role": "user", "content": prompt}]
                start = time.perf_counter()
                try:
                    response = client.chat.completions.create(
                        model=model_id,
                        messages=messages,
                        temperature=0,
                        max_tokens=4096,
                        stream=False,
                        extra_body={
                            "reasoning": {"effort": effort},
                            "provider": {
                                "order": ["groq"],
                                "allow_fallbacks": False,
                                "require_parameters": True,
                            },
                        },
                    )
                except APIError as exc:
                    elapsed = time.perf_counter() - start
                    print(f"{labels}  Elapsed: {elapsed:.2f} s", flush=True)
                    print(f"Error: {exc}", flush=True)
                    continue

                elapsed = time.perf_counter() - start
                choice = response.choices[0]
                details = getattr(response.usage, "completion_tokens_details", None)
                reasoning_tokens = getattr(details, "reasoning_tokens", None)

                print(f"{labels}  Elapsed: {elapsed:.2f} s", flush=True)
                print(f"Final answer: {choice.message.content}", flush=True)
                print(f"Finish reason: {choice.finish_reason}", flush=True)
                if choice.finish_reason == "length":
                    print("Incomplete: yes (token limit reached)", flush=True)
                print(
                    "Reasoning tokens: "
                    f"{reasoning_tokens if reasoning_tokens is not None else 'N/A'}",
                    flush=True,
                )
    finally:
        check_balance("after")


if __name__ == "__main__":
    main()
