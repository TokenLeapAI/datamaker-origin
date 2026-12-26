# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded.jsonl` | Stage 1 snapshot of documents |
| `dedup_kept.jsonl` / `dedup_dropped.jsonl` | URL + MinHash dedup |
| `filter_decisions.jsonl` / `filtered.jsonl` | Size / category / garbled / language decisions |
| `classified.jsonl` | Discipline and book/paper labels |
| `cleaned_chunks.jsonl` / `cleaned.jsonl` | LLM cleaning |
| `augmented.jsonl` | Paper rewrites; books keep cleaned text |
| `fidelity.jsonl` | Paper-rewrite fidelity scores |
| `decontam_dropped.jsonl` | 20-gram hits against `cleaned_text` concatenated with final `text` |
| `final.jsonl` | Curated pretraining documents |
| `run_summary.json` | Counts, model, artifact index |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

The runner returns 0 even if `final.jsonl` is empty.

## `filter_decisions.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Document id |
| `keep` | bool | Whether the row survived |
| `reasons` | string[] | `size`, `category`, `garbled`, `language` |
| `bytes` | int | UTF-8 byte length |

## `classified.jsonl`

Document fields plus `discipline`, `kind`, `discipline_source`, and `kind_source` (`metadata` or `llm`).

## `cleaned.jsonl` / `augmented.jsonl`

Classified fields plus `cleaned_text`. Augmented rows also have `text` and `stage` (`cleaned` or `augmented`).

## `fidelity.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Paper id |
| `score` | float / null | Parsed fidelity score |
| `keep` | bool | Missing score or score ≥ threshold |
| `raw` | string | Judge response |

## `final.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` / `url` / `kind` / `discipline` | mixed | Document identity and labels |
| `text` | string | Cleaned book text or rewritten paper text |
| `stage` | string | `cleaned` or `augmented` |
| `model` | string | Model id |
| `generated_at` | string | UTC timestamp |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `n_loaded` / `n_dedup` / `n_filtered` / `n_cleaned` / `n_final` | int | Stage counts |
| `model` | string | Model id |
| `artifacts` | string[] | Artifact filenames listed by the runner |
