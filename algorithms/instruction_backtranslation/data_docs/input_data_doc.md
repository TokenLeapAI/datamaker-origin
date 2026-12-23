# Input data

## `seeds.jsonl`

Human (or otherwise trusted) instruction–output pairs. Every seed is copied into `kept.jsonl`.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable seed id |
| `instruction` | string | yes | Instruction text |
| `output` | string | yes | Target response |

Quick fixture: one photosynthesis pair (`s1`) under `io_data/input_data/seeds.jsonl`.

## `corpus.jsonl`

Unlabeled human-written segments to backtranslate.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable segment id |
| `text` | string | yes | Segment text; whitespace-split for the `min_words` filter. Missing `text` is treated as `""`. |

Quick fixture: three rows under `io_data/input_data/corpus.jsonl` — mitochondria (`u1`), short spam (`u2`), Python sorting (`u3`).
