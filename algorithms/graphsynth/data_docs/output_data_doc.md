# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded_kg.json` / `loaded_schema.json` | Stage 1 snapshots |
| `factor_graph.json` | Attributes, unary potentials, PMI edges, exclusive groups |
| `sampled_subspaces.jsonl` | MH attribute sets plus move traces |
| `compiled_constraints.jsonl` | Subspaces plus 2-hop `allowed_entities` |
| `generated_raw.jsonl` | Per-attempt raw LLM text and parsed JSON |
| `verify_decisions.jsonl` | Schema and grounding / contradiction verdicts |
| `final.jsonl` | Accepted records |
| `run_summary.json` | Counts, model, artifact index |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

The runner returns 0 even if `final.jsonl` is empty.

## `sampled_subspaces.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | `z{i}` |
| `attributes` | string[] | Attributes on at the end of the chain |
| `trace` | object[] | Per-step `move`, `accepted`, `n_on` |

## `compiled_constraints.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Subspace id |
| `attributes` | string[] | Sampled attributes |
| `allowed_entities` | string[] | Sorted 2-hop neighborhood |

## `verify_decisions.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` / `attempt` | mixed | Sample id and generate attempt |
| `schema_ok` / `schema_reason` | mixed | JSON schema check |
| `ok` / `rollback` | bool | Grounding and contradiction verdict |
| `decisions` | object[] | Per-span results (`trie`, `in_closure`, `owa_accept`, `functional_contradiction`, …) |
| `blacklist` | string[] | Tails banned on the next attempt |

## `final.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Subspace id |
| `subspace` | string[] | Sampled attributes |
| `record` | object | Accepted JSON record |
| `model` | string | Generator model id |
| `generated_at` | string | UTC timestamp |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `n_samples` | int | Requested subspaces |
| `n_generated_attempts` | int | Generate calls, including retries |
| `n_final` | int | Accepted records |
| `model` | string | Model id |
| `artifacts` | string[] | Artifact filenames listed by the runner |
