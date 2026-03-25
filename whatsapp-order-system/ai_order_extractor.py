"""
OpenAI-backed grocery order extraction: raw message → validated ``dict`` (structured JSON).

- ``OPENAI_API_KEY`` from the environment; main API: ``extract_order_with_ai(message) -> dict``.
- Model returns JSON only; items use English names; missing quantity defaults to ``1``.
- Responses are parsed and checked with ``validate_order_response``; bad input raises ``ValueError``.

Shape matches ``order_response.schema.json`` (no extra keys).
"""
from __future__ import annotations

import json
import os
from typing import Any

from openai import APIConnectionError, APIStatusError, OpenAI

DEFAULT_MODEL = "gpt-4o-mini"

SYSTEM_PROMPT = """You extract grocery orders from one user message.
Return one JSON object only (no markdown, no commentary). Use exactly these keys and no others:

{
  "items": [ { "name": "<English product name>", "quantity": <positive integer> } ],
  "needs_clarification": <true|false>,
  "clarification_questions": [ "<string>", ... ],
  "customer_language": "<e.g. english, urdu, mixed>",
  "notes": "<non-product text or empty string>"
}

Rules: Normalize product names to English (e.g. doodh→milk). If quantity is missing, use 1.
needs_clarification false and clarification_questions [] when the order is clear.
"""


def _openai_error_message(exc: BaseException) -> str:
    if isinstance(exc, APIStatusError):
        code = None
        if isinstance(exc.body, dict):
            err = exc.body.get("error")
            code = err.get("code") if isinstance(err, dict) else exc.body.get("code")
        if exc.status_code == 401:
            return "OpenAI rejected the API key (401). Check OPENAI_API_KEY."
        if exc.status_code == 429 and code == "insufficient_quota":
            return (
                "OpenAI quota exceeded. Add billing at "
                "https://platform.openai.com/account/billing"
            )
        if exc.status_code == 429:
            return f"OpenAI rate limited (429): {exc.message}"
        return f"OpenAI API error ({exc.status_code}): {exc.message}"
    if isinstance(exc, APIConnectionError):
        return f"Could not reach OpenAI: {exc.message}"
    return str(exc)


def _default_item_quantities(items: list[Any]) -> None:
    for row in items:
        if isinstance(row, dict) and ("quantity" not in row or row["quantity"] is None):
            row["quantity"] = 1


_TOP_LEVEL_KEYS = (
    "items",
    "needs_clarification",
    "clarification_questions",
    "customer_language",
    "notes",
)

def _ordered_response(data: dict[str, Any]) -> dict[str, Any]:
    """Return a new dict with keys in the expected output order."""
    return {key: data[key] for key in _TOP_LEVEL_KEYS}


def validate_order_response(data: dict[str, Any]) -> None:
    """Check required keys, types, and item ``name`` / ``quantity``. Raises ``ValueError`` if invalid."""
    if not isinstance(data, dict):
        raise ValueError("Invalid order: root must be a JSON object")

    allowed = set(_TOP_LEVEL_KEYS)
    unknown = set(data.keys()) - allowed
    if unknown:
        raise ValueError(
            f"Invalid AI response: unknown keys {sorted(unknown)} (schema allows only {sorted(allowed)})"
        )

    for key in _TOP_LEVEL_KEYS:
        if key not in data:
            raise ValueError(f"Invalid AI response: missing {key}")

    if not isinstance(data["items"], list):
        raise ValueError("Invalid AI response: 'items' must be a list")
    if not isinstance(data["needs_clarification"], bool):
        raise ValueError("Invalid AI response: 'needs_clarification' must be a boolean")
    if not isinstance(data["clarification_questions"], list):
        raise ValueError("Invalid AI response: 'clarification_questions' must be a list")
    if not isinstance(data["customer_language"], str):
        raise ValueError("Invalid AI response: 'customer_language' must be a string")
    if not isinstance(data["notes"], str):
        raise ValueError("Invalid AI response: 'notes' must be a string")

    for i, q in enumerate(data["clarification_questions"]):
        if not isinstance(q, str):
            raise ValueError(
                f"Invalid AI response: clarification_questions[{i}] must be a string"
            )

    item_allowed = {"name", "quantity"}
    for idx, item in enumerate(data["items"]):
        if not isinstance(item, dict):
            raise ValueError(f"Invalid AI response: items[{idx}] must be an object")

        extra = set(item.keys()) - item_allowed
        if extra:
            raise ValueError(
                f"Invalid AI response: items[{idx}] unknown keys {sorted(extra)}"
            )

        if "name" not in item:
            raise ValueError(f"Invalid AI response: items[{idx}] missing 'name' (must be a string)")
        if not isinstance(item["name"], str):
            raise ValueError(
                f"Invalid AI response: items[{idx}] 'name' must be a string, not {type(item['name']).__name__}"
            )
        name = item["name"].strip()
        if not name:
            raise ValueError(
                f"Invalid AI response: items[{idx}] 'name' must be a non-empty string"
            )
        item["name"] = name

        if "quantity" not in item:
            raise ValueError(
                f"Invalid AI response: items[{idx}] ({name!r}) missing 'quantity' (must be an integer > 0)"
            )
        qty = item["quantity"]
        if isinstance(qty, bool) or not isinstance(qty, int):
            raise ValueError(
                f"Invalid AI response: items[{idx}] ({name!r}) 'quantity' must be an integer > 0, "
                f"not {type(qty).__name__}"
            )
        if qty < 1:
            raise ValueError(
                f"Invalid AI response: quantity for item at index {idx} ({name!r}) must be positive, got {qty}"
            )


def extract_order_with_ai(message: str) -> dict:
    """
    Parse ``message`` with OpenAI and return a validated order dict.

    Environment: ``OPENAI_API_KEY`` (required). Optional ``OPENAI_ORDER_MODEL`` (default ``gpt-4o-mini``).

    Raises ``ValueError`` for missing key, empty message, bad JSON, or invalid structure.
    Propagates OpenAI SDK errors (auth, quota, network, etc.).
    """
    if not os.environ.get("OPENAI_API_KEY", "").strip():
        raise ValueError("OPENAI_API_KEY is not set or is empty")
    text = str(message).strip()
    if not text:
        raise ValueError("message must be a non-empty string")

    model = os.environ.get("OPENAI_ORDER_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    raw = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ],
        temperature=0.2,
        response_format={"type": "json_object"},
    )

    content = raw.choices[0].message.content
    if not content or not content.strip():
        raise ValueError("Invalid AI response: empty content")

    try:
        data = json.loads(content)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON from AI: {e}") from e

    if not isinstance(data, dict):
        raise ValueError("Invalid AI response: root must be a JSON object")

    if isinstance(data.get("items"), list):
        _default_item_quantities(data["items"])

    validate_order_response(data)
    # Ensure stable key order for the UI / integrations that expect this format.
    return _ordered_response(data)


def extract_order_as_json(message: str, *, indent: int | None = 2) -> str:
    """Same as extract_order_with_ai, as a JSON string (UTF-8, non-ASCII preserved)."""
    return json.dumps(extract_order_with_ai(message), indent=indent, ensure_ascii=False)


if __name__ == "__main__":
    import sys

    demo = "I need 2 apples, doodh, and some bread"
    user_text = " ".join(sys.argv[1:]).strip()
    text = user_text or demo
    try:
        result = extract_order_with_ai(text)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    except ValueError as e:
        print(f"Error: {e}")
    except (APIStatusError, APIConnectionError) as e:
        print(_openai_error_message(e))
        
