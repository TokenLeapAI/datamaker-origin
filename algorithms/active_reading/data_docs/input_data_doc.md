# Input data

## `documents.jsonl`

One JSON object per line.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable document id |
| `text` | string | yes | Source chunk / article text (`{chunk}` in paper prompts) |

Quick fixture: two short Wikipedia-style paragraphs under `io_data/input_data/documents.jsonl`.

## `replay.jsonl`

Pretraining-replay stand-in for Appendix A’s ~10% DCLM mix.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Replay doc id |
| `text` | string | yes | Generic pretraining-style text |

Quick fixture: two short unrelated paragraphs under `io_data/input_data/replay.jsonl`.
