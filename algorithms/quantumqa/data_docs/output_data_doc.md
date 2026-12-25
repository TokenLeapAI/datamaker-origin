# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded_sources.jsonl` | Stage 1 snapshot of source notes |
| `seeds_raw.jsonl` | Extracted seeds before cosine dedup |
| `seeds.jsonl` | Seeds kept after dedup |
| `seed_dups.json` | Dropped seed ids with `dup_of` and cosine |
| `topics_raw.jsonl` | Decomposed topics before cosine dedup |
| `topics.jsonl` | Topics kept after dedup |
| `topic_dups.json` | Dropped topic ids |
| `qa_raw.jsonl` | Generated items before CoT |
| `qa_cot.jsonl` | Items after adaptive CoT injection |
| `ses_signals.jsonl` | SES stand-in results |
| `critic.jsonl` | LLM critic PASS / FAIL |
| `verified.jsonl` | Items that passed SES and critic |
| `pii_dropped.jsonl` | Ids dropped for email / phone matches |
| `deduped.jsonl` | Verified items after question near-dup |
| `qa_dups.json` | Dropped question ids |
| `hitl.jsonl` | HITL stand-in decisions, including regeneration audits |
| `final.jsonl` | HITL PASS items, plus regenerated PASS items if `hitl_tau` was exceeded |
| `run_summary.json` | Counts, hyperparameters, HITL error rate |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

If no seeds or topics are produced, the run raises. If `final.jsonl` is empty, the run exits with code 1.

## `seeds.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | `{source_id}-seed-{i}` |
| `source_id` | string | Parent source id |
| `theorem` | string | Extracted theorem / claim |
| `principle` | string | Short principle text |
| `keywords` | string[] | Keywords from the extractor |
| `text` | string | `theorem + " " + principle`, used for dedup |

## `topics.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | `{seed_id}-topic-{i}` |
| `seed_id` | string | Parent seed id |
| `topic` | string | Topic string |
| `keywords` | string[] | Topic or seed keywords |
| `text` | string | Same as `topic`; used for dedup |

## `qa_raw.jsonl` / `qa_cot.jsonl` / `verified.jsonl` / `deduped.jsonl` / `final.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | `q-NN`, or `q-NN-r` after regeneration |
| `data_type` | string | One of the five task types |
| `question` | string | Question text |
| `options` | object | Choice map for Multiple Choice; otherwise `{}` |
| `answer` | string | Answer text or choice key |
| `difficulty` | string | `Undergraduate`, `Graduate`, or `Research` |
| `keywords` | string[] | Up to 6 keywords |
| `topic` | string | Source topic |
| `cot` | string | `<think>` trace for Problem Solving; empty otherwise |
| `cot_raw` | string | Present after CoT: first 200 chars of the CoT response |
| `ses` | object | Present after verification |
| `critic` | string | Present after verification: `PASS` or `FAIL` |

## `ses_signals.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Item id |
| `corr` / `phys` | bool | Correctness / physics stand-in flags |
| `status` | string | e.g. `Corr Pass\|Phys Pass` |
| `notes` | string[] | Rule notes |
| `pass` | bool | `corr and phys` |

## `critic.jsonl` / `hitl.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Item id |
| `decision` | string | `PASS` or `FAIL` |
| `raw` | string | Critic response |
| `reason` | string | HITL rationale |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `counts` | object | `sources`, `seeds`, `topics`, `qa_raw`, `verified`, `deduped`, `final` |
| `hyperparameters` | object | `model`, `dedup_cosine`, `hitl_tau` |
| `hitl_error_rate` | float | FAIL rate on the first HITL pass |
| `artifacts` | string[] | Artifact filenames listed by the runner |
