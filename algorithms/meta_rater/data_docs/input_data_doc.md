# Input data

## `docs.jsonl`

One JSON object per line. Pretraining-style documents to score and select.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable document id |
| `content` | string | yes | Document text scored by rule features and LLM raters |

Quick fixture: five short documents under `io_data/input_data/docs.jsonl` — photosynthesis (`d1`), spam (`d2`), transformers (`d3`), a fox story (`d4`), and gradient descent (`d5`).
