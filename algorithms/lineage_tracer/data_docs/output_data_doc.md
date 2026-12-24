# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded_datasets.jsonl` | Stage 1 snapshot of the dataset catalog |
| `loaded_samples.jsonl` | Stage 1 snapshot of instruction samples |
| `validated.jsonl` | Datasets that passed validation |
| `rejected.jsonl` | Dropped datasets with `reason` (`duplicate`, `unavailable`, `pre-2020`) |
| `cleaned_docs.jsonl` | Docs after code-fence / HTML stripping |
| `trace_raw.jsonl` | Raw LLM traces plus parsed source records |
| `nodes.jsonl` | Lineage nodes with degrees and `leaf` |
| `edges.jsonl` | Kept source→target edges |
| `sampled.jsonl` | Instruction rows from selected leaves, before quality filters |
| `final.jsonl` | Samples after length, language, exact-Q, and near-dup filters |
| `run_summary.json` | Counts, selected leaves, model, artifact index |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

If `final.jsonl` is empty, the run exits with code 1.

## `rejected.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Canonical dataset id |
| `reason` | string | `duplicate`, `unavailable`, or `pre-2020` |

## `trace_raw.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Dataset being traced |
| `raw` | string | LLM response |
| `parsed` | object[] | `{source, relation, confidence, evidence}` |

## `nodes.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Dataset id |
| `name` | string | Display name |
| `domain` | string | Domain label |
| `release_date` | string | Catalog date, or `2021-01` for newly discovered sources |
| `format` | string | `qa` unless the catalog set `non-qa` |
| `sources` | string[] | Kept upstream source ids |
| `in_degree` | int | Incoming kept edges |
| `out_degree` | int | Outgoing kept edges |
| `leaf` | bool | `true` when `in_degree == 0` |

## `edges.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `source` | string | Upstream dataset id |
| `target` | string | Downstream dataset id |
| `relation` | string | e.g. `aggregation`, `distillation` |
| `confidence` | float | Trace confidence in `[0, 1]` |
| `evidence` | string | Short quote from the docs |

## `final.jsonl`

Original sample fields: `id`, `dataset_id`, `instruction`, `input`, `output`.

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `datasets` | int | Loaded catalog size |
| `validated` | int | Datasets kept after validation |
| `nodes` / `edges` | int | Graph size |
| `leaves_selected` | string[] | Leaf ids used for sampling |
| `sampled` | int | Rows drawn from those leaves |
| `final` | int | Rows in `final.jsonl` |
| `model` | string | Tracer model id |
| `artifacts` | string[] | Artifact filenames listed by the runner |
