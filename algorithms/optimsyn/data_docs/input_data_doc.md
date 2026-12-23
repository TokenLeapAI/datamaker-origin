# Input data

## `documents.jsonl`

One JSON object per line. `id` and `text` are required strings.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Seed document id |
| `text` | string | yes | Document used for rubric and QA generation |
| `domain` | string | no | Per-doc domain; empty / missing falls back to config `domain` |

Quick fixture: three docs under `io_data/input_data/documents.jsonl` (`hss_rome` history, `med_insulin` medicine, `hss_enlighten` history). `quick.yaml` sets `max_docs: 2`, so only the first two rows are processed.

## `validation.jsonl`

One JSON object per line. The loader requires `question`.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | no | Stored as a string (`"None"` if missing) |
| `question` | string | yes | Validation question used in the influence proxy and refine prompt |
| `answer` | string | no | Concatenated with the question for the TF-IDF proxy (empty if missing) |

Quick fixture: three items (`v1`, `v2`, `v3`) under `io_data/input_data/validation.jsonl`. The refine prompt lists at most the first three validation questions.
