# Input data

## `documents.jsonl`

One JSON object per line.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Page id |
| `domain` | string | yes | Domain label; must appear in `model_matrix.json` `domains` |
| `text` | string | yes | Page text (copied to keep/filter rows) |
| `n_tokens` | int | no | Token count used for domain caps and the budget (default `1` if omitted) |

Quick fixture: eight short pages under `io_data/input_data/documents.jsonl` across `wiki`, `spam`, `code`, `forum`, and `arxiv`.

## `model_matrix.json`

A single JSON object.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `domains` | list[string] | yes | Domain names, same order as each BPB row |
| `models` | list[string] | yes | Model ids, same order as BPB rows |
| `bpb` | list[list[float]] | yes | `models × domains` bits-per-byte matrix |

Quick fixture: 4 models × 5 domains under `io_data/input_data/model_matrix.json`.

## `benchmarks.json`

A single JSON object.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `models` | list[string] | yes | Model ids (documentation of the error vector order) |
| `error` | list[float] | yes | Per-model benchmark error; length must match `bpb` rows |

Quick fixture: four mock errors under `io_data/input_data/benchmarks.json`. `run.py` correlates against `error` and does not re-check `models`.
