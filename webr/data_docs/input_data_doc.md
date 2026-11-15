# Input: web documents

JSONL path from config key `web_docs`. One JSON object per line.

## Required fields

| Field | Type | Notes |
|-------|------|-------|
| `webpage` | string | Raw web document text; blank-line (`\n\n`) sections enable truncation |

## Optional fields

| Field | Type | Notes |
|-------|------|-------|
| `id` | string | Stable document id; default `web_<line_no>` if omitted |
| `domain` | string | Illustrative label (`general` / `math` / `code`); not used for routing in the quick run |

## Quick fixture

`io_data/input_data/web_docs.jsonl` — 6 short documents (4 general, 1 math, 1 code) so category sixths are exact: 2 `WI_all`, 2 `WI_part`, 1 `WR_all`, 1 `WR_part`.
