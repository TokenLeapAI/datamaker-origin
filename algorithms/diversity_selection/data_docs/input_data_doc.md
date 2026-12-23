# Input data

## `documents.jsonl`

One JSON object per line. Candidate pretraining-style documents.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable document id |
| `text` | string | yes | Document body used for vocab, clustering, and influence |

Quick fixture: eight short documents under `io_data/input_data/documents.jsonl` (LM / training sentences plus spam and filler).

## `reference.jsonl`

One JSON object per line. Reference texts for the influence proxy (paper: LAMBADA-style set).

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable reference id |
| `text` | string | yes | Reference body; vectorized with the candidate vocabulary |

Quick fixture: two short sentences under `io_data/input_data/reference.jsonl`.
