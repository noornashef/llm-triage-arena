import os

import redis


def main():
    client = redis.Redis.from_url(
        os.environ["REDIS_URL"], decode_responses=True
    )
    client.set("assignment1:test", "hello")
    print(client.get("assignment1:test"))
    client.delete("assignment1:test")


if __name__ == "__main__":
    main()
