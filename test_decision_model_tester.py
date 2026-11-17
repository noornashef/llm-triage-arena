"""Offline checks using copies of the invented decision response."""

import copy
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from decision_model_tester import needs_human_review, validate_answer

EXAMPLE = json.loads(
    Path(__file__).with_name("decision_response.example.json").read_text(
        encoding="utf-8"
    )
)


def response_copy():
    return copy.deepcopy(EXAMPLE)


def test_example_uses_chosen_probability_not_confidence():
    response = response_copy()
    response["answers"]["department"]["confidence"] = 0.01
    route, probability = validate_answer(response)
    assert route.department == "docking"
    assert route.priority == "normal"
    assert route.needs_clarification is False
    assert probability == 0.88
    assert not needs_human_review(route, probability)


@pytest.mark.parametrize("noul, expected", [(0, False), (0.499, False), (0.5, True), (1, True)])
def test_noul_threshold(noul, expected):
    response = response_copy()
    response["answers"]["needs_clarification"]["noul"] = noul
    route, _ = validate_answer(response)
    assert route.needs_clarification is expected


@pytest.mark.parametrize(
    "bad_value", [None, True, False, "0.8", float("nan"), float("inf"), -0.01, 1.01]
)
@pytest.mark.parametrize("field", ["noul", "probability"])
def test_rejects_invalid_numbers(field, bad_value):
    response = response_copy()
    if field == "noul":
        response["answers"]["needs_clarification"]["noul"] = bad_value
    else:
        response["answers"]["department"]["probabilities"]["docking"] = bad_value
    with pytest.raises(ValueError):
        validate_answer(response)


@pytest.mark.parametrize("field", ["noul", "probability", "department", "priority"])
def test_rejects_missing_fields(field):
    response = response_copy()
    if field == "noul":
        del response["answers"]["needs_clarification"]["noul"]
    elif field == "probability":
        del response["answers"]["department"]["probabilities"]["docking"]
    else:
        del response["answers"][field]["choice"]
    with pytest.raises(KeyError):
        validate_answer(response)


@pytest.mark.parametrize("field", ["department", "priority"])
def test_route_rejects_invalid_choice(field):
    response = response_copy()
    response["answers"][field]["choice"] = "invalid"
    if field == "department":
        response["answers"]["department"]["probabilities"]["invalid"] = 0.9
    with pytest.raises(ValidationError):
        validate_answer(response)


def test_low_probability_requires_review_without_changing_route():
    response = response_copy()
    response["answers"]["department"]["probabilities"]["docking"] = 0.79
    route, probability = validate_answer(response)
    assert route.department == "docking"
    assert needs_human_review(route, probability)


def test_unknown_requires_review_even_with_high_probability():
    response = response_copy()
    response["answers"]["department"]["choice"] = "unknown"
    response["answers"]["department"]["probabilities"]["unknown"] = 0.99
    route, probability = validate_answer(response)
    assert route.department == "unknown"
    assert needs_human_review(route, probability)
