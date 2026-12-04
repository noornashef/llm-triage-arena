import os

import redis


def main():
    client = redis.Redis.from_url(
        os.environ["REDIS_URL"], decode_responses=True
    )
    client.set("triage:test", "hello")
    print(client.get("triage:test"))
    client.delete("triage:test")


if __name__ == "__main__":
    main()
