# Input data

## `seeds.jsonl`

One JSON object per line. Seed QA used to extract knowledge points and condition synthesis.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable seed id |
| `question` | string | yes | Seed question text |
| `answer` | string | no | Seed answer; concatenated into the annotation text |
| `type` | string | no | e.g. `Essay-Question`; copied through annotation |

Quick fixture: five short algebra / line items under `io_data/input_data/seeds.jsonl` (`s1`–`s5`).

## `eval_bench.jsonl`

Holdout items used only for decontamination.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Benchmark item id |
| `question` | string | no | Benchmark question |
| `answer` | string | no | Benchmark answer |
| `final_answer` | string | no | Alternate answer field, also concatenated |

A generated row is dropped if it shares a 10-gram with any concatenated bench text, or if token cosine vs a bench item is ≥ `decontam_cosine`.

Quick fixture: two unrelated items (`capital of France`, `photosynthesis`).
