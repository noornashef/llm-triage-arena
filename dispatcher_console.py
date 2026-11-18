"""Interactive single-message classification without changing model settings."""

from classification import MODEL_IDS, classify
from tracing_support import traced_call

METHOD_CHOICES = {
    "1": ("rules", "Rules"),
    "2": ("local", "Local"),
    "3": ("hosted", "Chat"),
    "4": ("jev", "Jev"),
    "5": ("mercury", "Mercury"),
}
HOSTED = frozenset(("hosted", "jev", "mercury"))


def _required(label, read):
    while True:
        value = read(f"{label}: ")
        if value.strip():
            return value
        print(f"Please enter a {label.lower()}")


def _method(read):
    while True:
        for choice, (_, name) in METHOD_CHOICES.items():
            print(f"{choice}. {name}")
        choice = read("Method: ").strip()
        if choice in METHOD_CHOICES:
            return METHOD_CHOICES[choice]
        print("Please choose 1 to 5")


def _reported_cost(result):
    """Sum reported attempt costs; unknown attempts are not zero-cost calls."""
    costs = [a.metadata.get("cost") for a in result.attempts]
    known = [cost for cost in costs if cost is not None]
    if not known:
        return "N/A"
    total = f"{sum(known):.6f}"
    if len(known) != len(costs):
        total += f" (partial; {len(known)}/{len(costs)} reported)"
    return total


def _display_error(result):
    if result.method in HOSTED:
        if result.error == "Missing configuration or response field" and not result.attempts:
            return "Hosted key or configuration missing"
        if result.error in ("HTTP 401", "HTTP 403"):
            return f"Hosted key rejected or access denied ({result.error})"
        if result.error == "HTTP 402":
            return "Shared hosted balance exhausted (HTTP 402)"
    return result.error or "Classification failed"


def print_single_result(result, name):
    print(f"Method: {name}")
    print(f"Model: {result.model_id}")
    if result.route is None:
        print("Status: error")
        print(f"Error: {_display_error(result)}")
    else:
        print("Status: success")
        print(f"Department: {result.route.department}")
        print(f"Priority: {result.route.priority}")
        print(f"Needs clarification: {str(result.route.needs_clarification).lower()}")
    print(f"Attempts: {len(result.attempts)}")
    print(f"Elapsed seconds: {result.elapsed_seconds:.3f}")
    if result.method in HOSTED:
        print(f"Reported cost USD: {_reported_cost(result)}")
    else:
        print("API cost USD: 0")
    if result.method == "local":
        if result.cache_unavailable:
            print("Cache: unavailable")
        else:
            print(f"cache_hit={result.cache_hit}")
    if result.method in ("jev", "mercury") and result.route is not None:
        probability = result.department_probability
        print(f"Department probability: {probability if probability is not None else 'N/A'}")
        if result.route.department == "unknown" or (
            probability is not None and probability < 0.8
        ):
            print("Needs human review: true")


def classify_one(read=None):
    """Prompt for only one selected method, then show a labelled result block."""
    if read is None:
        read = input
    subject = _required("Subject", read)
    body = _required("Body", read)
    method, name = _method(read)
    model = "N/A" if method == "rules" else MODEL_IDS[method]
    print(f"Selected method: {name}")
    print(f"Model: {model}")
    print("Processing...")
    result = (
        traced_call(lambda: classify(method, subject, body))
        if method == "hosted" else classify(method, subject, body)
    )
    print_single_result(result, name)
