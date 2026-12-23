# Input data

## `documents.jsonl`

One JSON object per line. Duplicate `id` values are rejected.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Candidate document id |
| `text` | string | yes | Document text for clustering and QA extraction |

Quick fixture: eight rows under `io_data/input_data/documents.jsonl` (math, code, and one ads/noise doc).

## `reference.jsonl`

One JSON object per line. The loader builds `text` as `Q: {question}\nA: {answer}` for embeddings / OT.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | no | Reference id (defaults to `ref_{line}` if missing) |
| `question` | string | yes | Reference question |
| `answer` | string | yes | Reference answer |

Quick fixture: four pairs (`ref_math_1`, `ref_math_2`, `ref_code_1`, `ref_code_2`) under `io_data/input_data/reference.jsonl`.
