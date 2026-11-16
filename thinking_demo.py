"""Run this small example against your own local Ollama service.

Check your hardware and choose a model first. Set ollama_model in
course_models.json. Start Ollama and pull that exact model name.
For the default model: ollama pull qwen3:0.6b
From the project root run: uv run python thinking_demo.py
No API key or extra Python package is needed. Change PROMPT and try it again.
"""

import json
from pathlib import Path
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

MODEL = json.loads(
    Path(__file__).with_name("course_models.json").read_text(encoding="utf-8")
)["ollama_model"]
PROMPT = "A robot carries 17 boxes with 23 bolts in each box. How many bolts?"
URL = "http://127.0.0.1:11434/api/chat"


def ask(think):
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": PROMPT}],
        "think": think,
        "stream": False,
        "options": {"temperature": 0, "num_predict": 2048},
    }
    request = Request(
        URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = perf_counter()
    with urlopen(request, timeout=300) as response:
        result = json.load(response)
    elapsed = perf_counter() - started
    if result.get("error"):
        raise ValueError(result["error"])
    message = result["message"]
    print(f"\nthink={think} | model={MODEL} | elapsed={elapsed:.2f}s")
    print("Thinking output:\n", message.get("thinking") or "[No thinking returned]")
    print("Final answer:\n", message.get("content") or "[No final answer returned]")
    if result.get("done_reason") == "length":
        print("The output limit was reached. This is not a complete response.")
    return result


def main():
    print("The first request may include model loading. This is not a speed benchmark.")
    for think in (True, False):
        try:
            ask(think)
        except (HTTPError, URLError, TimeoutError, ValueError, KeyError) as error:
            print(f"Local request failed: {error}")
            print("Check that Ollama is running and the model is downloaded.")
            raise SystemExit(1) from error


if __name__ == "__main__":
    main()
