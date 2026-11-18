import json
import sys

from routing_schema import Route
from rules import route_rules


def show_rules():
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


def main():
    print("1. Rules demonstration")
    print("2. Local cache: two five-message passes")
    print("3. Local cache development checks")
    choice = sys.argv[1] if len(sys.argv) > 1 else input("Choose 1, 2 or 3: ")
    if choice in ("1", "--rules"):
        show_rules()
    elif choice in ("2", "--cache"):
        from cache_demo import run_two_passes

        run_two_passes()
    elif choice in ("3", "--cache-checks"):
        from cache_demo import run_development_checks

        run_development_checks()
    else:
        raise SystemExit("Unknown option")


if __name__ == "__main__":
    main()
