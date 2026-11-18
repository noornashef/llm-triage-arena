"""Offline checks for the Redis-backed local method and its demonstration."""

import hashlib
import json
from types import SimpleNamespace

import redis

import cache_demo
import classification
import local_model_tester as local
from routing_schema import Route

ROUTE = Route(department="cargo", priority="normal", needs_clarification=False)


class FakeRedis:
    def __init__(self):
        self.values = {}
        self.writes = []

    def get(self, key):
        return self.values.get(key)

    def set(self, key, value, *, ex):
        self.values[key] = value
        self.writes.append((key, value, ex))

    def delete(self, *keys):
        for key in keys:
            self.values.pop(key, None)

    def expire(self, key, ttl):
        return key in self.values


def fake_post(*args, **kwargs):
    return SimpleNamespace(
        raise_for_status=lambda: None,
        json=lambda: {"message": {"content": ROUTE.model_dump_json()}},
    )


def test_key_covers_subject_body_model_policy_schema_and_settings(monkeypatch):
    subject, body = "subject", "body"
    inputs = {"subject": subject, "body": body, **local.local_payload(subject, body)}
    expected = "assignment1:" + hashlib.sha256(
        json.dumps(inputs, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    assert local.cache_key(subject, body) == expected
    assert len({local.cache_key(subject, body), local.cache_key(subject + "!", body),
                local.cache_key(subject, body + "!"),
                local.cache_key(subject, body, policy=local.POLICY + " changed")}) == 4
    monkeypatch.setattr(local, "MODEL", "another-model")
    with_new_model = local.cache_key(subject, body)
    assert with_new_model != expected
    monkeypatch.setattr(local.Route, "model_json_schema", lambda: {"changed": True})
    assert local.cache_key(subject, body) != with_new_model
    monkeypatch.setattr(local, "local_payload", lambda *a, **k: {"settings": "changed"})
    assert local.cache_key(subject, body) != expected


def test_local_miss_then_hit_and_invalid_saved_route(monkeypatch, capsys):
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")
    client = FakeRedis()
    monkeypatch.setattr(local, "_redis_client", lambda: client)
    posts = []

    def post(*args, **kwargs):
        posts.append(1)
        return fake_post(*args, **kwargs)

    monkeypatch.setattr(local.httpx, "post", post)
    first = classification.classify("local", "s", "b")
    second = classification.classify("local", "s", "b")
    assert first.route == second.route == ROUTE
    assert not first.cache_hit and second.cache_hit
    assert len(first.attempts) == 1 and second.attempts == []
    key, saved, ttl = client.writes[0]
    assert key.startswith("assignment1:") and ttl == 28_800
    assert Route.model_validate_json(saved) == ROUTE
    client.values[key] = '{"department":"invalid"}'
    third = classification.classify("local", "s", "b")
    assert third.route == ROUTE and not third.cache_hit
    assert len(posts) == 2
    assert "Invalid cached Route" in capsys.readouterr().out


def test_redis_failure_falls_back_and_uses_short_timeouts(monkeypatch, capsys):
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6379/0")
    options = []

    def from_url(*args, **kwargs):
        options.append(kwargs)
        raise redis.ConnectionError("offline")

    monkeypatch.setattr(local.redis.Redis, "from_url", from_url)
    monkeypatch.setattr(local.httpx, "post", fake_post)
    result = classification.classify("local", "s", "b")
    assert result.route == ROUTE and not result.cache_hit
    assert options == [{"decode_responses": True, "socket_connect_timeout": 2,
                        "socket_timeout": 2}]
    assert "Warning: Redis unavailable" in capsys.readouterr().out


def test_redis_read_and_write_failures_do_not_fail_classification(monkeypatch, capsys):
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")
    monkeypatch.setattr(local.httpx, "post", fake_post)

    class BrokenRead(FakeRedis):
        def get(self, key):
            raise redis.ConnectionError("read failed")

    class BrokenWrite(FakeRedis):
        def set(self, key, value, *, ex):
            raise redis.ConnectionError("write failed")

    monkeypatch.setattr(local, "_redis_client", lambda: BrokenRead())
    assert classification.classify("local", "s", "b").route == ROUTE
    monkeypatch.setattr(local, "_redis_client", lambda: BrokenWrite())
    assert classification.classify("local", "s", "b").route == ROUTE
    output = capsys.readouterr().out
    assert "read failed" in output and "write failed" in output


def test_no_invalid_answer_is_cached(monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")
    client = FakeRedis()
    monkeypatch.setattr(local, "_redis_client", lambda: client)
    monkeypatch.setattr(local.httpx, "post", lambda *a, **k: SimpleNamespace(
        raise_for_status=lambda: None,
        json=lambda: {"message": {"content": "not JSON"}},
    ))
    result = classification.classify("local", "s", "b")
    assert result.error == "Invalid model answer"
    assert client.writes == []


def test_two_passes_count_retries_and_timer_boundaries(monkeypatch, capsys):
    client = FakeRedis()
    client.values["other-prefix:key"] = "untouched"
    monkeypatch.setattr(cache_demo, "_redis_client", lambda: client)
    calls = []

    def classify(method, subject, body, *, message_id):
        calls.append(message_id)
        pass_number = (len(calls) - 1) // 5
        count = 2 if pass_number == 0 and message_id == "dev-005" else (1 - pass_number)
        return SimpleNamespace(route=ROUTE, cache_hit=bool(pass_number),
                               attempts=[object()] * count)

    monkeypatch.setattr(cache_demo, "classify", classify)
    clock = iter((10.0, 12.5, 20.0, 20.1))
    monkeypatch.setattr(cache_demo.time, "perf_counter", lambda: next(clock))
    cache_demo.run_two_passes()
    output = capsys.readouterr().out
    assert "First pass" in output and "Second pass" in output
    assert "Ollama requests: 6" in output  # One real retry, not five.
    assert "Ollama requests: 0" in output
    assert "Total seconds: 2.500" in output
    assert "Total seconds: 0.100" in output
    assert len(calls) == 10 and client.values["other-prefix:key"] == "untouched"


def test_development_checks_use_short_ttl_and_restore(monkeypatch, capsys):
    client = FakeRedis()
    monkeypatch.setattr(cache_demo, "_redis_client", lambda: client)
    seen = []
    monkeypatch.setattr(cache_demo, "_show_check", lambda *a, **k: seen.append(k))
    monkeypatch.setattr(cache_demo.time, "sleep", lambda seconds: seen.append(seconds))
    cache_demo.run_development_checks()
    assert seen[:2] == [{}, {}]
    assert seen[2]["policy"] != local.POLICY
    assert seen[3:] == [{"ttl": 2}, 3, {"ttl": 2}]
    output = capsys.readouterr().out
    assert "Policy change check" in output and "Changed policy, expect miss:" in output
