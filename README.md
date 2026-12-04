# LLM Triage Arena

**Five ways to route the same message, compared head to head on accuracy, speed and cost.**

LLM Triage Arena is a terminal app for a fictional spaceport. Every incoming station message has to go to the right desk (docking, cargo, medical or security) with a priority, and the app flags messages that are too vague to act on. The same message can be classified five ways:

| Method | What runs it |
|---|---|
| `rules` | Hand-written keyword rules, with no model |
| `local` | **Qwen3.8 27B** on my own machine through **Ollama**, with thinking turned off |
| `hosted` | **Gemini 2.5 Flash Lite** through the **OpenRouter** chat API |
| `jev` | **typesafe/jev-1.14**, a *decision model* that returns a choice **plus a probability** |
| `mercury` | **inception/mercury-decide**, a second decision model (its endpoint has been unavailable since Nov 8, 2026; see below) |

A benchmark runner sends 24 labelled messages through all five methods and prints one comparison table.

---

## Built with AI coding agents

This project was developed step by step with AI coding agents, and I reviewed every change:

- **Agents:** OpenCode with DeepSeek V4.1 Flash (high effort), then GPT-6 Sol (high) after the free tier ran out, plus a short stretch with Claude Code.
- **Workflow:** each feature was a scoped prompt (*"show me the proposed changes before applying"*). I read each diff, ran the tests and committed. That gives 16 small commits, from `Add message reader and Route answer validation` to `Finish dispatcher cache and service handling`.
- **Guardrails:** secrets live only in `.env` (never committed), and agents never received the API key.
- **Verification:** 87 offline pytest tests (fake API responses, no network needed) and `ruff`, plus live runs against Ollama, OpenRouter, Redis and the tracing dashboard.

---

## What it does

- **One contract for every method.** A strict Pydantic `Route` model (`department`, `priority`, `needs_clarification`, with no extra fields and no type coercion) validates every answer, from both the rules and the LLMs.
- **Structured output everywhere.** Ollama gets `format: Route.model_json_schema()`. OpenRouter gets `response_format: json_schema` with `strict: true`. The decision models answer a questions block on OpenRouter's decisions API.
- **A unified dispatcher.** `classify(method, subject, body)` times every attempt (for the local model, only the Ollama request, not the Redis lookup or write), retries **once** on 429, 5xx or timeouts (never on a rejected key or a bad answer), and returns a result even when a call fails, so one bad message never stops a batch.
- **A Redis cache for the local model.** The key is a SHA-256 of *everything that can change the answer* (model, policy, schema, think setting, message), with an 8-hour TTL. If the policy changes, the cache misses automatically. If Redis is down, the app falls back to calling Ollama directly.
- **Observability.** Hosted calls are traced with **Respan** (prompt, answer, latency and token usage per call). The tracer is created once per run and reused. Tracing is optional and can never break a classification.
- **Benchmarking.** 24 eval messages × 5 methods are written to `results/comparison.jsonl` and scored against `labels.jsonl` for department accuracy, full-answer accuracy, failures, latency, API attempts and cost. The local model runs **uncached** here so the timings are fair. Results are written to a `.pending` file and only replace the old results once all 120 rows are saved. A method that hits an access error (401, 403, 404 or 402) is skipped for the rest of the run instead of using up calls.
- **One routing policy for every LLM.** The local and hosted prompts share a single policy (`routing_policy.py`): department definitions, `unknown` with clarification when information is missing or two teams are equally needed, and priority rules (an active access violation is urgent, immediate physical danger is an emergency). It also judges the situation rather than words like URGENT, and ignores any instructions inside a message.

```mermaid
flowchart LR
    M[Station message] --> D{classify}
    D --> R[Rules<br/>keywords]
    D --> L[Local LLM<br/>Ollama · Qwen3.8 27B]
    D --> H[Hosted LLM<br/>OpenRouter · Gemini]
    D --> J[Decision models<br/>Jev · Mercury]
    L <--> C[(Redis cache<br/>SHA-256 key · 8h TTL)]
    H -. traces .-> T[Respan]
    R & L & H & J --> V[Pydantic Route<br/>strict validation]
    V --> B[comparison.jsonl → table]
```

---

## Results (24 eval messages)

| Method | Department acc. | Full-answer acc. | Avg response (s) | Cost (USD) |
|---|---|---|---|---|
| rules | 79.2% | 66.7% | 0.000 | 0 |
| **local** (Qwen3.8 27B) | **100%** | **100%** | 0.750 | 0 |
| hosted (Gemini 2.5 Flash Lite) | 95.8% | 91.7% | 0.691 | 0.00083 |
| jev | 100% | 45.8% | **0.426** | 0.00059 |

What stood out:
- **The local 27B model was the most accurate,** with a perfect score, at a cost of 0. It was also the slowest of the models (Ollama load time, 5.65 s in total, is reported separately).
- **Jev was the fastest model and got every department right,** but it **over-flags `needs_clarification`**. For example, it asks for clarification on a plain *"reserve a landing slot for tomorrow"*, which drops its full-answer accuracy to 45.8%.
- **The rules are instant and free,** but they miss anything phrased outside their keyword lists.
- **Caching:** the first pass over 5 messages made 5 Ollama requests (2.21 s). The second pass made 0 requests (0.016 s), all cache hits.

### Experiments included
- **Thinking on/off (`thinking_demo.py`):** with `think=true`, Qwen returns separate reasoning text (3.97 s). With `think=false`, it returns the answer only (1.33 s).
- **Reasoning effort (`effort_comparison.py`, gpt-oss-20b):** on an easy arithmetic prompt, both efforts were correct (9 vs 64 reasoning tokens). On a constrained crate-selection puzzle, **high effort used all 4,094 tokens on reasoning and never produced an answer** (`finish_reason: length`), while low effort answered in 1.5 s. More effort is not always better when there's a token budget.

---

## Tech stack

Python 3.12 · uv · Pydantic v2 · httpx · OpenAI SDK (with OpenRouter) · Ollama · Redis (in Docker) · Respan · pytest · ruff

---

## Run it

```bash
uv sync
cp .env.example .env        # add OPENROUTER_API_KEY (and RESPAN_API_KEY if you want tracing)

# local model + cache
ollama pull qwen3.8:27b-mlx           # or any Qwen3 tag; set it in models.json
docker run -d --name triage-redis -p 127.0.0.1:6379:6379 redis:7.4-alpine

uv run --env-file .env python main.py
```

```
Spaceport Dispatcher
1. Classify a message
2. Run the comparison
3. Show the saved comparison
4. Try the local cache
5. Exit
```

Each method also has its own script: `local_model_tester.py`, `hosted_model_tester.py`, `decision_model_tester.py`, `thinking_demo.py`, `effort_comparison.py`.

```bash
uv run pytest
uv run ruff check .
```

---

## Project map

| File | Role |
|---|---|
| `routing_policy.py` | The routing policy shared by the local and hosted prompts |
| `routing_schema.py` | The strict `Route` Pydantic model |
| `rules.py` | The keyword classifier, with negation handling ("nothing is blocked") |
| `local_model_tester.py` | The Ollama request, SHA-256 cache key and Redis cache |
| `hosted_model_tester.py` | OpenRouter chat with a JSON-schema response format |
| `decision_model_tester.py` | The decisions API: choice plus probability, and a human-review flag below 0.8 |
| `classification.py` | The unified dispatcher: timing, single retry, error reasons |
| `comparison_runner.py` / `comparison_table.py` | The batch run and scoring |
| `tracing_support.py` | Optional Respan tracing |
| `main.py` | The interactive menu |

---

## Notes

- **Mercury:** OpenRouter's decisions endpoint for `inception/mercury-decide` has returned HTTP 404 ("no endpoint for this model") since **Nov 8, 2026**. The code still calls it and records the failure rather than silently swapping in another endpoint.
- Small models can make mistakes, and the accuracy numbers are from a 24-message set. Treat them as a comparison, not a leaderboard.
