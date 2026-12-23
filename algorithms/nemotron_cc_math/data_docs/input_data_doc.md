# Input data

## `documents.jsonl`

One JSON object per line. The loader parses JSON objects and does not enforce a schema beyond that; the pipeline reads `id`, `text`, and optional `url`.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes (in practice) | Page id copied through clean / corpus / reject rows |
| `text` | string | yes (in practice) | Lynx-like page text, including boilerplate |
| `url` | string | no | Copied to `cleaned.jsonl` and `corpus.jsonl` |

Quick fixture: five pages under `io_data/input_data/documents.jsonl` (`page_frac`, `page_quad`, `page_frac_dup`, `page_spam`, `page_linear`).

## `benchmarks.jsonl`

One JSON object per line. Each row should provide `text` or `question`.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `text` | string | one of `text` / `question` | Benchmark string for TF-IDF decontamination |
| `question` | string | one of `text` / `question` | Used when `text` is missing |
| `id` | string | no | Ignored |

Empty / non-string benchmark values are dropped. Quick fixture: `gsm_sample` and `math_sample` under `io_data/input_data/benchmarks.jsonl`.
