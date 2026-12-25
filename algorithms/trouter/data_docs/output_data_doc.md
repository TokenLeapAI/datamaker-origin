# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded_domains.jsonl` | Stage 1 snapshot of kept domain seeds |
| `subcategories_raw.jsonl` | Per-domain raw subcategory LLM responses and parsed nodes |
| `difficulty_raw.jsonl` | Per-subcategory raw difficulty LLM responses and parsed nodes |
| `taxonomy.json` | Domain → subcategory → difficulty tree after critique |
| `qa_raw.jsonl` | Parsed QA pairs before near-dup |
| `dedup_decisions.jsonl` | Keep / drop decisions with similarity and backend |
| `qa_dedup.jsonl` | QA pairs kept after near-dup |
| `final.jsonl` | Deduped QA plus judge `performance` and token-cost stand-in |
| `run_summary.json` | Domain, profile, QA, and model counts |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

If `final.jsonl` is empty, the run exits with code 1.

## `subcategories_raw.jsonl` / `difficulty_raw.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `domain` | string | Parent domain name |
| `subcategory` | string | Present on difficulty rows |
| `raw` | string | LLM response |
| `nodes` | object[] | Parsed `{name, definition, example}` before critique |

## `taxonomy.json`

Array of domain objects. Each has the seed fields plus `subcategories`. Each subcategory has `name`, `definition`, `example`, and `difficulties` (`name`, `definition`, `example`).

## `qa_raw.jsonl` / `qa_dedup.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | `{domain}\|{subcategory}\|{difficulty}\|{i}` |
| `domain` / `subcategory` / `difficulty` | string | Profile path |
| `question` | string | Generated question |
| `answer` | string | Generated answer |

## `dedup_decisions.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | QA id |
| `keep` | bool | Whether the row was kept |
| `sim` | float | Similarity vs the matching kept question (drop rows only) |
| `against` | string | Kept QA id that triggered the drop |
| `backend` | string | `minilm` or `jaccard` |

## `final.jsonl`

Same fields as `qa_dedup.jsonl`, plus:

| Field | Type | Description |
|-------|------|-------------|
| `performance` | float | Judge score in `[0, 1]` |
| `cost` | float | `max(1, word_count) / 100` stand-in |
| `model` | string | Generator model id |
| `generated_at` | string | UTC timestamp |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `domains` | int | Loaded domain count |
| `profiles` | int | Difficulty profiles after taxonomy expansion |
| `qa_raw` | int | Parsed QA count |
| `qa_kept` | int | QA count after near-dup |
| `final` | int | Rows in `final.jsonl` |
| `model` | string | Model id |
