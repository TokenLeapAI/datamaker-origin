# Input data

## `domains.jsonl`

One JSON object per line. Seed domain descriptions used to expand the taxonomy.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `name` | string | yes | Domain name; used in prompts and QA ids |
| `definition` | string | yes | What tasks belong in the domain |
| `example` | string | yes | One representative query or request |

Quick fixture: two official-style seeds under `io_data/input_data/domains.jsonl` — Mathematics (`What is the derivative of sin(x)?`) and Creative Writing (`Write a short story about a robot who learns to paint.`).
