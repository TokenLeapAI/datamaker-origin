# Input data

## `documents.jsonl`

One JSON object per line. Low-resource medical posts to pre-annotate.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable document id |
| `text` | string | yes | Source post text |
| `source` | string | no | Corpus label copied through to `final.jsonl` |

Quick fixture: three Bahasa Indonesia posts under `io_data/input_data/documents.jsonl` — diabetes symptoms and metformin, prolonged productive cough, and sudden stroke-like symptoms. These are original fixture texts, not Alodokter dumps.
