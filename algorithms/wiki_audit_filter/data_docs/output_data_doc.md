# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded.jsonl` | Stage 1 snapshot of input articles |
| `script_filtered.jsonl` | Articles kept after script filtering |
| `script_decisions.jsonl` | Per-article script stats and empty-drop flag |
| `exact_dedup.jsonl` | Articles kept after exact-hash dedup |
| `exact_dropped.jsonl` | Exact duplicates and the kept id |
| `minhash_dedup.jsonl` | Articles kept after MinHash near-dup |
| `minhash_dropped.jsonl` | Near-duplicates, matched id, and Jaccard estimate |
| `edition_stats.jsonl` | Per-edition remaining document / character rates |
| `quality_tiers.json` | Edition stats plus assigned `tier` |
| `final.jsonl` | MinHash survivors with `tier` |
| `run_summary.json` | Counts, hyperparameters, tiers, artifact index |
| `run.log` | Stage logs |

The runner returns 0 even if `final.jsonl` is empty.

## `script_decisions.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Article id |
| `lang` | string | Edition code |
| `scripts` | string[] | Scripts used |
| `chars_in` / `chars_out` / `chars_removed` | int | Lengths before / after filtering |
| `dropped_empty` | bool | `true` if the filtered text was empty |

## `exact_dropped.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Dropped article id |
| `lang` | string | Edition code |
| `hash` | string | MD5 of tokenized text |
| `kept_id` | string | First article with that hash |

## `minhash_dropped.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Dropped article id |
| `lang` | string | Edition code |
| `duplicate_of` | string | Kept article id |
| `jaccard_est` | float | MinHash Jaccard estimate |

## `edition_stats.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `lang` | string | Edition code |
| `language` | string | Display name, or the code if unmapped |
| `raw_docs` / `kept_docs` | int | Article counts before / after filters |
| `raw_chars` / `kept_chars` | int | Character counts; kept chars use script-filtered text |
| `pct_remaining_docs` / `pct_remaining_chars` | float | Retention percentages used by k-means |

## `final.jsonl`

Kept article fields plus:

| Field | Type | Description |
|-------|------|-------------|
| `chars_removed_script` | int | Characters removed in stage 2 |
| `exact_hash` | string | MD5 used in stage 3 |
| `tier` | int | Edition quality tier (`1` is highest retention) |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `counts` | object | `loaded`, `script_kept`, `exact_kept`, `minhash_kept`, `final`, `exact_dropped`, `minhash_dropped` |
| `hyperparameters` | object | Jaccard threshold, permutations, shingle size, k-means k |
| `tiers` | object | Language code → tier |
| `artifacts` | string[] | Artifact filenames listed by the runner |
