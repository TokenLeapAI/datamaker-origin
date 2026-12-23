# Input data

## `documents.jsonl`

One JSON object per line.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable document id |
| `text` | string | yes | Document text (missing `text` is treated as `""`) |

Quick fixture: five short rows under `io_data/input_data/documents.jsonl` (`d1`–`d5`), including an exact duplicate (`d3` of `d1`), punctuation boilerplate (`d2`), and PII-like strings (`d1`/`d3` email, `d4` IP and phone).

## `benchmarks.jsonl`

Eval items used for the contamination upper bound.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Benchmark / example id |
| `inputs` | string[] | yes | Strings that must **all** appear in one document to flag contamination |

Quick fixture: `boolq_sample` (one capital-of-France string, present in `d1`/`d3`) and `rte_sample` (requires both `football match` and a missing phrase).
