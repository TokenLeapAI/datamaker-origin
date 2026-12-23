# Input data

## `questions.jsonl`

One JSON object per line. Duplicate `id` values are rejected.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Seed question id |
| `question` | string | yes | Exam-style question text |
| `discipline` | string | no | Passed into the extract prompt (default `Other`) |
| `difficulty` | string | no | Passed into the extract prompt (default `Hard`) |
| `answer` | string | no | Loaded if present; unused by later stages |

Quick fixture: three seeds (`seed_q1` Natural Science, `seed_q2` Technology & Engineering, `seed_q3` Math) under `io_data/input_data/questions.jsonl`.

## `documents.jsonl`

One JSON object per line. Duplicate `id` values are rejected.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Document id |
| `text` | string | yes | Passage used for retrieval and grounded synthesis |
| `source` | string | no | Copied into corpus rows only with `--include-extra-fields` (default `unknown`) |

Quick fixture: `doc_newton`, `doc_calvin`, `doc_git` under `io_data/input_data/documents.jsonl`.

## `benchmarks.jsonl`

One JSON object per line. Each row must have `text` or `question`.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `text` | string | one of `text` / `question` | Benchmark string for n-gram decontamination |
| `question` | string | one of `text` / `question` | Used when `text` is missing |
| `id` | string | no | Ignored by the loader |

Quick fixture: two strings under `io_data/input_data/benchmarks.jsonl`.
