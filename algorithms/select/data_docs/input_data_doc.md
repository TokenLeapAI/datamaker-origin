# Input data

## `documents.jsonl`

One JSON object per line. Raw webpage texts to refine.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable document id |
| `text` | string | yes | Raw webpage text, including chrome and boilerplate |
| `url` | string | no | Source URL copied through to outputs |

Quick fixture: five pages under `io_data/input_data/documents.jsonl` — a clean mortgage note, a yoga note with nav / copyright / tracker, a redirect stub, a news blurb with skip links, and a duplicated printing-history page.
