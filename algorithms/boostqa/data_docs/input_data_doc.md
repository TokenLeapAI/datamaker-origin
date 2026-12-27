# Input data

## `seeds.jsonl`

One JSON object per line. Heterogeneous seed rows.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable seed id |
| `text` | string | no | Full seed text. Used when present; otherwise `question` |
| `question` | string | no | Fallback seed text |
| `answer` | string | no | Optional seed answer; unused by annotation |
| `source` | string | no | `qa`, `web`, or `book` |
| `seed_format` | string | no | Prompt label such as `QA pair`, `web`, or `book` (default `QA pair`) |

## `probe.jsonl`

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Probe item id |
| `discipline` | string | yes | Discipline bucket for accuracy |
| `question` | string | yes | Probe question, including options if needed |
| `gold` | string | yes | Gold letter `A`–`D` |

## `benchmark.jsonl`

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `text` | string | yes | Holdout text used for n-gram and Jaccard decontamination |

Quick fixture: three seeds, two probe items, and two benchmark rows under `io_data/input_data/`.
