"""Spaceport Dispatcher interactive menu."""

import os

import httpx
import redis

import comparison_table
from cache_demo import run_two_passes
from dispatcher_console import classify_one
from local_model_tester import MODEL, _redis_client
from tracing_support import traced_call


def _short_reason(error):
    """Avoid dumping response bodies or a traceback for expected file failures."""
    return str(error).splitlines()[0][:120] or type(error).__name__


def _run_comparison(read):
    print(
        "This runs 24 messages with each of 5 methods and uses OpenRouter credit. "
        "Check your balance on openrouter.ai."
    )
    print(f"Continuing will replace {comparison_table.RESULTS_PATH} if it exists.")
    while True:
        answer = read("Continue? (y/n): ").strip().lower()
        if answer == "n":
            print("Cancelled")
            return
        if answer == "y":
            try:
                traced_call(comparison_table.run_and_report)
            except (OSError, ValueError, KeyError, TypeError, UnicodeError) as error:
                print(f"Comparison unavailable: {_short_reason(error)}")
            return


def _show_saved():
    try:
        rows = comparison_table.read_saved()
        comparison_table.score(rows)
        print(f"Loaded results: {comparison_table.RESULTS_PATH}")
        comparison_table.print_table(rows)
    except FileNotFoundError:
        print("No saved comparison yet.")
    except (OSError, ValueError, KeyError, TypeError, UnicodeError) as error:
        print(f"Cannot read saved comparison: {_short_reason(error)}")


def _local_ready():
    url = os.environ.get("OLLAMA_BASE_URL")
    if not url:
        return False
    try:
        response = httpx.get(f"{url.rstrip('/')}/api/tags", timeout=2)
        response.raise_for_status()
        return any(model.get("name") == MODEL for model in response.json()["models"])
    except (httpx.HTTPError, KeyError, ValueError, TypeError):
        return False


def _redis_ready():
    client = _redis_client()
    if client is None:
        return False
    try:
        return bool(client.ping())
    except (redis.RedisError, OSError):
        return False


def _try_cache():
    print("Local cache demonstration")
    if not _local_ready():
        print("Local model unavailable. Start Ollama and check the model name.")
        return
    if not _redis_ready():
        print("Cache unavailable; using Ollama without caching")
    run_two_passes()


def main(read=None):
    if read is None:
        read = input
    print("Spaceport Dispatcher")
    while True:
        print("1. Classify a message")
        print("2. Run the comparison")
        print("3. Show the saved comparison")
        print("4. Try the local cache")
        print("5. Exit")
        try:
            choice = read("Choice: ").strip()
            if choice == "1":
                classify_one(read=read)
            elif choice == "2":
                _run_comparison(read)
            elif choice == "3":
                _show_saved()
            elif choice == "4":
                _try_cache()
            elif choice == "5":
                print("Goodbye!")
                return
            else:
                print("Please choose 1 to 5")
        except EOFError:
            print("Goodbye!")
            return


if __name__ == "__main__":
    main()
