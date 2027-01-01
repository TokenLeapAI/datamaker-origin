# Input data

## `seeds.jsonl`

One JSON object per line. Human-style seed instructions.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable seed id |
| `prompt` | string | yes | Seed user instruction |

Quick fixture: four seeds under `io_data/input_data/seeds.jsonl`. `s3` duplicates `s1`; `s4` is the short prompt `hi`.

## `docs.jsonl`

Grounding corpus for retrieval and instruction synthesis.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable document id |
| `document` | string | yes | Source paragraph used for grounding and generation |

Quick fixture: three short documents under `io_data/input_data/docs.jsonl` — Etsy selling (`d1`), PyTorch DQN debugging (`d2`), and sourdough baking (`d3`).
