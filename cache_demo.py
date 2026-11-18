"""Local-only Redis cache demonstration and separate development checks."""

import time

import redis

from classification import classify
from local_model_tester import (
    CACHE_TTL,
    POLICY,
    _redis_client,
    cache_key,
    load_message,
    prepare_local,
)

MESSAGE_IDS = ("dev-001", "dev-005", "dev-009", "dev-010", "dev-013")


def _delete_keys(client, keys):
    if client is None:
        return
    try:
        client.delete(*keys)
    except (redis.RedisError, OSError) as error:
        print(f"Warning: Redis unavailable ({error}); could not clear cache keys.")


def run_two_passes():
    """Time each complete pass, excluding key removal and summary printing."""
    messages = [load_message(message_id) for message_id in MESSAGE_IDS]
    _delete_keys(
        _redis_client(),
        [cache_key(message["subject"], message["body"]) for message in messages],
    )
    for label in ("First pass", "Second pass"):
        print(label)
        requests = 0
        start = time.perf_counter()
        for message in messages:
            result = classify(
                "local", message["subject"], message["body"], message_id=message["id"]
            )
            requests += len(result.attempts)
            status = "success" if result.route is not None else "error"
            print(f"ID: {message['id']} | status={status} | cache_hit={result.cache_hit}")
        elapsed = time.perf_counter() - start
        print(f"Ollama requests: {requests}")
        print(f"Total seconds: {elapsed:.3f}")


def _show_check(message, *, policy=None, ttl=CACHE_TTL):
    try:
        route, metadata = prepare_local(
            message["subject"], message["body"], policy=policy, ttl=ttl
        )()
    except Exception as error:  # noqa: BLE001 - one failed development check should not stop the next
        print(f"ID: {message['id']} | status=error | cache_hit=False | {error}")
    else:
        print(
            f"ID: {message['id']} | status=success | "
            f"cache_hit={metadata.get('cache_hit', False)}"
        )
        return route
    return None


def run_development_checks():
    """Demonstrate policy invalidation and expiration, separate from the menu pass."""
    message = load_message(MESSAGE_IDS[0])
    client = _redis_client()
    if client is None:
        print("Redis is required to verify policy and expiry misses.")
        return

    changed_policy = POLICY + "\nTreat routine requests as normal priority."
    original_key = cache_key(message["subject"], message["body"])
    changed_key = cache_key(message["subject"], message["body"], policy=changed_policy)

    print("Policy change check")
    _delete_keys(client, [original_key, changed_key])
    print("Original policy, fill cache:")
    _show_check(message)
    print("Original policy, confirm hit:")
    _show_check(message)
    print("Changed policy, expect miss:")
    _show_check(message, policy=changed_policy)
    _delete_keys(client, [changed_key])

    print("Expiry check")
    _delete_keys(client, [original_key])
    _show_check(message, ttl=2)
    time.sleep(3)
    _show_check(message, ttl=2)
    try:
        client.expire(original_key, CACHE_TTL)
    except (redis.RedisError, OSError) as error:
        print(f"Warning: Redis unavailable ({error}); could not restore eight-hour TTL.")
