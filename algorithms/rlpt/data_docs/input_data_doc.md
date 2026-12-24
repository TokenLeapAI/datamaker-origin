# Input data

## `documents.jsonl`

One JSON object per line. Pretraining-style passages.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable document id |
| `text` | string | yes | Passage text; later split into sentence segments |

Quick fixture: five rows under `io_data/input_data/documents.jsonl` — a photosynthesis paragraph with an email, a near-copy without the email, a short coffee how-to, a harmful page, and a benchmark leak.

## `benchmarks.jsonl`

Holdout items used only for contamination filtering.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Benchmark item id |
| `text` | string | yes | Benchmark text; a document is dropped if this string appears in it or 8-gram Jaccard is ≥ 0.5 |

Quick fixture: one row, `What is the capital of France?`.
