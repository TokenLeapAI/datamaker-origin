# Input data

## `documents.jsonl`

One JSON object per line. Raw web-like candidate texts.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable document id |
| `text` | string | yes | Candidate page / tutorial text |
| `url` | string | no | Source URL; copied through rule filter and labeling, not used by the rule check |

Quick fixture: six short candidates under `io_data/input_data/documents.jsonl` (how-to pages, a cat blog, a too-short click line, and an ad-like line).
