# Input data

**File:** `io_data/input_data/corpus.jsonl`

Each line is a JSON object:

| Field | Required | Type | Notes |
|-------|----------|------|-------|
| `id` | yes | string | Unique document id |
| `text` | yes | string | Raw article / passage text |

The quick-run fixture has 6 short Wikipedia-style articles (Apollo / plant biology) with trailing `See also` / `References` sections so Stage-2 stripping is exercised.
