# Input data

## `documents`

JSONL stand-in for SmolLM-Corpus documents. The paper expands `fineweb-edu-dedup` and also uses `cosmopedia`, `python-edu`, and `open-web-math`. No URL or dump fields are required; genre and audience are generated from the raw text.

Each line is a JSON object:

| Field | Required | Type | Notes |
|-------|----------|------|-------|
| `id` | yes | string | Unique document id |
| `text` | yes | string | Non-empty source passage |
| `source` | no | string | Subsource name. Missing values are stored as `unknown` |

Quick-run fixture: `io_data/input_data/documents.jsonl` (three short passages: photosynthesis, Python lists, equivalent fractions).
