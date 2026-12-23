# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `qa_pairs.jsonl` | Kept extract+refine instruction pairs (warmup and MAB) |
| `rejected.jsonl` | Empty extracts and extract/refine failures |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

This pipeline does **not** write `loaded_*.jsonl`, `warmup_raw.jsonl`, `clusters.json`, `mab_pulls.jsonl`, `extract_raw.jsonl`, or `run_summary.json`.

## `qa_pairs.jsonl`

Warm-up rows:

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | `warmup_{source_doc_id}_{n}` |
| `source_doc_id` | string | Document id |
| `cluster_id` | int | Always `-1` |
| `question` | string | Refined question |
| `answer` | string | Refined answer |
| `stage` | string | `warmup` |

MAB rows:

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | `mab_{source_doc_id}_{n}` |
| `source_doc_id` | string | Document id |
| `cluster_id` | int | Selected cluster index |
| `question` | string | Refined question |
| `answer` | string | Refined answer |
| `stage` | string | `mab` |
| `model` | string | Config `model` |
| `generated_at` | string | UTC ISO timestamp |

Extract keeps at most two pairs before the refine call. Pair `id` uses the kept-pair counter at write time.

## `rejected.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `stage` | string | `warmup` or `mab_extract` |
| `reason` | string | `extract_failed` or `empty_pairs` |
| `source_doc_id` | string | Document id |
| `cluster_id` | int | Present on MAB rejects |
| `error` | string | Present when `reason` is `extract_failed` |
