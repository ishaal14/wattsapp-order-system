# WhatsApp order system

Turn messy grocery-style messages into structured data: a **rule-based parser** for fast local parsing, and an **OpenAI-backed extractor** for richer understanding (language, notes, clarification).

## Layout

```
whatsapp-order-system/
├── order_parser.py
├── test_order_parser.py
├── ai_order_extractor.py
├── test_ai_order_extractor.py
├── README.md
├── requirements.txt
└── Makefile
```

Also included: `order_response.schema.json` (JSON shape for AI output), `pytest.ini` (optional `@pytest.mark.integration`).

## Setup

```bash
cd whatsapp-order-system
pip install -r requirements.txt
# Set your OpenAI API key (AI extraction only)

# PowerShell:
$env:OPENAI_API_KEY="sk-..."

# Or (Git Bash / bash):
export OPENAI_API_KEY="sk-..."

# Optional: choose a model (default is gpt-4o-mini)
$env:OPENAI_ORDER_MODEL="gpt-4o-mini"
```

## Tests

```bash
# Unit tests (default: integration tests are opt-in)
python -m pytest -q

# Same as above
make test
```

## Integration Test (Optional, Live OpenAI)

This test calls the real OpenAI API and may fail if you have no quota / rate limits.

```bash
# PowerShell:
$env:RUN_INTEGRATION="1"
python -m pytest -q -m integration -o addopts=

# Or via make (should work cross-platform on Windows):
make test-integration
```

## Test Manually

### Rule-based parser (local, no API key)

```bash
python order_parser.py "2 milk and eggs"
```

### AI extractor (needs `OPENAI_API_KEY`)

From the folder:

```bash
python ai_order_extractor.py "2 doodh aur anday bhej do"
```

Or in Python:

```python
from ai_order_extractor import extract_order_with_ai

result = extract_order_with_ai("2 doodh aur anday bhej do")
print(result)  # should match the required JSON shape
```

## Parser behaviour

- Separators: commas, `and`, and `aur` (word boundaries, any casing).
- Missing quantity means 1.
- Repeated items are merged; quantities are summed.
