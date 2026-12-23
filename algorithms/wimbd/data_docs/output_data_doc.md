# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded.jsonl` | Stage 1 snapshot of input documents |
| `dup_report.jsonl` | Per-document MD5 of `text` |
| `ngrams.json` | N-gram size, unique count, and top 20 `(ngram, count)` pairs |
| `pii_hits.jsonl` | Per-document regex hits |
| `contamination.jsonl` | Per-benchmark upper-bound contamination result |
| `run_summary.json` | End-of-run counts and artifact index |
| `run.log` | Stage logs |

This audit writes reports only; it does not emit a filtered training corpus.

## `dup_report.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Document id |
| `md5` | string | Hex MD5 of UTF-8 `text` |

## `ngrams.json`

| Field | Type | Description |
|-------|------|-------------|
| `n` | int | `ngram_n` used |
| `top` | array | Up to 20 `[ngram, count]` pairs, most frequent first |
| `unique` | int | Number of distinct n-grams |

## `pii_hits.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Document id |
| `hits.email` | string[] | Email regex matches |
| `hits.phone` | string[] | Phone regex matches |
| `hits.ip` | string[] | IPv4 regex matches |
| `n_hits` | int | Total match count across the three lists |

## `contamination.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `benchmark_id` | string | Benchmark `id` |
| `contaminated` | bool | True if any document contains every `inputs` string |
| `docs` | string[] | Ids of documents that contain all input strings |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `docs` | int | Document count |
| `dup_groups` | int | MD5 values shared by more than one document |
| `docs_with_pii` | int | Documents with `n_hits > 0` |
| `contaminated_benchmarks` | int | Benchmarks with `contaminated: true` |
| `artifacts` | string[] | Artifact filenames listed by the runner |
