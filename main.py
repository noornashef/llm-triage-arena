import json

from routing_schema import Route
from rules import route_rules

with open("dev.jsonl", encoding="utf-8") as f:
    messages = [json.loads(line) for line in f]

messages_by_id = {message["id"]: message for message in messages}

for message_id in ("dev-001", "dev-002", "dev-010", "dev-019", "dev-022", "dev-023"):
    message = messages_by_id[message_id]
    answer = route_rules(message["subject"], message["body"])
    route = Route.model_validate(answer)

    print(f"ID: {message['id']}  Subject: {message['subject']}")
    print(f"Department: {route.department}")
    print(f"Priority: {route.priority}")
    print(f"Needs clarification: {str(route.needs_clarification).lower()}")
    print()
