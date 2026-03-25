# Order parser

Small utility that turns messy grocery-style text into item names and quantities.

## Setup

From the project folder:

```bash
pip install -r requirements.txt
```

## Run tests

```bash
pytest -q
```

## Try the parser

**From the command line** — pass the order as one line (quote it if it has spaces):

```bash
python order_parser.py "2 milk and eggs"
```

With **no** arguments, a small built-in demo runs instead:

```bash
python order_parser.py
```

**From Python** — call `parse_order` with a string (that string is the whole order):

In code, the only structured parser API is **`parse_order(text) -> dict[str, int]`** (item name → total quantity; key order is first-seen):

```python
from order_parser import parse_order, format_order

parse_order("2 milk and eggs")
# {"milk": 2, "eggs": 1}

parse_order("2 milk aur eggs and bread")
# {"milk": 2, "eggs": 1, "bread": 1}

format_order(parse_order("2 milk and eggs"))
# ["milk x2", "eggs x1"]
```

## Behaviour

- Separators: commas, `and`, and `aur` (word boundaries, any casing).
- Missing quantity means 1.
- Repeated items are merged; quantities are summed.
- Extra spaces are normalized.
