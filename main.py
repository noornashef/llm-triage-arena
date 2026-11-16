import json

from routing_schema import Route

with open("dev.jsonl", encoding="utf-8") as f:
    first_line = f.readline()

message = json.loads(first_line)
print(message)

# Every method returns exactly these three fields and nothing else.
route = Route(
    department="docking",
    priority="normal",
    needs_clarification=False,
)
print(route.model_dump())
