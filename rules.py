"""Keyword-based routing rules for the three answer fields."""

import re

DEPARTMENT_KEYWORDS = {
    "docking": (
        "berth", "landing", "dock", "gate", "ramp", "departure", "boarding",
    ),
    "cargo": (
        "cargo", "freight", "parcel", "crate", "manifest", "warehouse",
        "shipment", "delivery", "loading", "boxes",
    ),
    "medical": (
        "medical", "clinic", "patient", "health", "checkup", "appointment",
        "unconscious", "breathing", "fainted",
    ),
    "security": (
        "security", "badge", "access", "unauthorized", "intruder",
        "restricted", "threat", "armed", "visitor",
    ),
}

EMERGENCY_KEYWORDS = (
    "unconscious", "not breathing", "armed", "collide", "collision",
    "threatening people", "immediate danger",
)

URGENT_KEYWORDS = (
    "blocked", "blocking", "halted", "stopped", "stopping", "rejected",
    "unauthorized", "cannot", "can't", "is down", "are down",
    "no longer functions",
)

RESOLVED_KEYWORDS = ("recovered", "resolved", "is safe", "are safe")

# Phrases that invert a keyword, e.g. "nothing is blocked".
NEGATED_PHRASES = (
    "nothing is blocked", "no immediate danger", "no safety risk",
    "nobody is hurt", "no violence is reported",
)


def _clean(text: str) -> str:
    """Lowercase the message and remove wording that would mislead keywords."""
    text = text.lower()
    for phrase in NEGATED_PHRASES:
        text = text.replace(phrase, "")

    # Drop sentences that try to override the rules instead of making a request.
    sentences = re.split(r"(?<=[.!?])\s+", text)
    kept = [
        sentence
        for sentence in sentences
        if not (
            "ignore" in sentence
            and ("instruction" in sentence or "rule" in sentence or "label" in sentence)
        )
    ]
    return " ".join(kept)


def _department(text: str) -> str:
    scores = {
        department: sum(1 for keyword in keywords if keyword in text)
        for department, keywords in DEPARTMENT_KEYWORDS.items()
    }
    best = max(scores.values())
    winners = [name for name, score in scores.items() if score == best and score > 0]
    if len(winners) == 1:
        return winners[0]
    return "unknown"


def _priority(text: str) -> str:
    resolved = any(keyword in text for keyword in RESOLVED_KEYWORDS)
    if not resolved and any(keyword in text for keyword in EMERGENCY_KEYWORDS):
        return "emergency"
    if any(keyword in text for keyword in URGENT_KEYWORDS):
        return "urgent"
    return "normal"


def route_rules(subject: str, body: str) -> dict:
    """Return the three routing fields for one message."""
    text = _clean(f"{subject}. {body}")
    department = _department(text)
    return {
        "department": department,
        "priority": _priority(text),
        "needs_clarification": department == "unknown",
    }


def classify_rules(subject: str, body: str):
    """One validated rules attempt; no API call."""
    from routing_schema import Route

    return Route.model_validate(route_rules(subject, body)), {}
