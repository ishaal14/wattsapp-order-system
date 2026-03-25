import json
import os
from unittest.mock import MagicMock

import pytest
from openai import OpenAIError

from ai_order_extractor import (
    extract_order_as_json,
    extract_order_with_ai,
    validate_order_response,
)


def _fake_completion(content: str):
    class Msg:
        def __init__(self, c):
            self.content = c

    class Choice:
        def __init__(self, c):
            self.message = Msg(c)

    class Resp:
        def __init__(self, c):
            self.choices = [Choice(c)]

    return Resp(content)


def _patch_openai_client(monkeypatch, completion_content: str):
    mock_inst = MagicMock()
    mock_inst.chat.completions.create.return_value = _fake_completion(completion_content)
    monkeypatch.setattr("ai_order_extractor.OpenAI", MagicMock(return_value=mock_inst))


def test_valid_response(monkeypatch):
    payload = {
        "items": [{"name": "milk", "quantity": 2}],
        "needs_clarification": False,
        "clarification_questions": [],
        "customer_language": "english",
        "notes": "",
    }

    _patch_openai_client(monkeypatch, json.dumps(payload))

    result = extract_order_with_ai("2 milk")
    assert result["items"][0]["name"] == "milk"
    assert result["items"][0]["quantity"] == 2


def test_missing_keys(monkeypatch):
    _patch_openai_client(monkeypatch, "{}")

    with pytest.raises(ValueError, match=r"Invalid AI response: missing items"):
        extract_order_with_ai("anything")


def test_unknown_top_level_key_rejected(monkeypatch):
    payload = {
        "items": [],
        "needs_clarification": False,
        "clarification_questions": [],
        "customer_language": "english",
        "notes": "",
        "extra": 1,
    }
    _patch_openai_client(monkeypatch, json.dumps(payload))
    with pytest.raises(ValueError, match=r"unknown keys"):
        extract_order_with_ai("milk")


def test_validate_order_response_requires_item_name_and_quantity():
    with pytest.raises(ValueError, match=r"missing 'name'"):
        validate_order_response(
            {
                "items": [{"quantity": 1}],
                "needs_clarification": False,
                "clarification_questions": [],
                "customer_language": "english",
                "notes": "",
            }
        )

    with pytest.raises(ValueError, match=r"'name' must be a string"):
        validate_order_response(
            {
                "items": [{"name": 99, "quantity": 1}],
                "needs_clarification": False,
                "clarification_questions": [],
                "customer_language": "english",
                "notes": "",
            }
        )

    with pytest.raises(ValueError, match=r"missing 'quantity'"):
        validate_order_response(
            {
                "items": [{"name": "milk"}],
                "needs_clarification": False,
                "clarification_questions": [],
                "customer_language": "english",
                "notes": "",
            }
        )


def test_unknown_item_key_rejected(monkeypatch):
    payload = {
        "items": [{"name": "milk", "quantity": 1, "sku": "x"}],
        "needs_clarification": False,
        "clarification_questions": [],
        "customer_language": "english",
        "notes": "",
    }
    _patch_openai_client(monkeypatch, json.dumps(payload))
    with pytest.raises(ValueError, match=r"items\[0\] unknown keys"):
        extract_order_with_ai("milk")


def test_invalid_quantity(monkeypatch):
    payload = {
        "items": [{"name": "milk", "quantity": 0}],
        "needs_clarification": False,
        "clarification_questions": [],
        "customer_language": "english",
        "notes": "",
    }

    _patch_openai_client(monkeypatch, json.dumps(payload))

    with pytest.raises(ValueError, match=r"milk.*must be positive"):
        extract_order_with_ai("invalid quantity")


def test_empty_item_name(monkeypatch):
    payload = {
        "items": [{"name": "   ", "quantity": 1}],
        "needs_clarification": False,
        "clarification_questions": [],
        "customer_language": "english",
        "notes": "",
    }
    _patch_openai_client(monkeypatch, json.dumps(payload))

    with pytest.raises(ValueError, match=r"non-empty string"):
        extract_order_with_ai("something")


def test_invalid_json(monkeypatch):
    _patch_openai_client(monkeypatch, "not valid json {")

    with pytest.raises(ValueError, match=r"Invalid JSON from AI"):
        extract_order_with_ai("order text")


def test_default_quantity_when_omitted(monkeypatch):
    payload = {
        "items": [{"name": "bread"}],
        "needs_clarification": False,
        "clarification_questions": [],
        "customer_language": "english",
        "notes": "",
    }

    _patch_openai_client(monkeypatch, json.dumps(payload))

    result = extract_order_with_ai("bread please")
    assert result["items"][0]["quantity"] == 1


def test_missing_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        extract_order_with_ai("milk")


def test_roman_urdu_mixed_order_shape(monkeypatch):
    payload = {
        "items": [
            {"name": "milk", "quantity": 2},
            {"name": "eggs", "quantity": 1},
        ],
        "needs_clarification": False,
        "clarification_questions": [],
        "customer_language": "urdu",
        "notes": "bhej do",
    }
    _patch_openai_client(monkeypatch, json.dumps(payload))

    result = extract_order_with_ai("2 doodh aur anday bhej do")
    assert result == payload


def test_extract_order_as_json_roundtrip(monkeypatch):
    payload = {
        "items": [{"name": "milk", "quantity": 2}],
        "needs_clarification": False,
        "clarification_questions": [],
        "customer_language": "english",
        "notes": "",
    }
    _patch_openai_client(monkeypatch, json.dumps(payload))

    out = extract_order_as_json("2 milk", indent=None)
    assert json.loads(out) == payload


@pytest.mark.integration
def test_integration_live_openai():
    """Optional: real API call. Run with RUN_INTEGRATION=1 and OPENAI_API_KEY set."""
    if os.environ.get("RUN_INTEGRATION") != "1":
        pytest.skip("Set RUN_INTEGRATION=1 to run integration tests (requires OPENAI_API_KEY)")
    if not os.environ.get("OPENAI_API_KEY", "").strip():
        pytest.skip("OPENAI_API_KEY is not set")

    try:
        result = extract_order_with_ai("2 doodh aur anday bhej do")
    except OpenAIError as e:
        pytest.skip(f"OpenAI unavailable for optional integration test: {e}")

    validate_order_response(result)
    assert isinstance(result["items"], list)
    assert len(result["items"]) >= 1
