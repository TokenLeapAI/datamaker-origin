# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded_visits.jsonl` | Stage 1 snapshot of visits |
| `loaded_codes.jsonl` | Stage 1 snapshot of the code catalog |
| `code_marginals.jsonl` | Visit counts and `p_code` per catalog code |
| `pair_stats.jsonl` | All unordered catalog pairs with co-visit and temporal metrics |
| `filter_decisions.jsonl` | Keep / drop reason per pair |
| `filtered_pairs.jsonl` | Selected pairs after support filters and `max_pairs` |
| `relation_raw.jsonl` | Raw LLM relation responses plus parse fields |
| `node_desc_raw.jsonl` | Raw LLM node-description responses |
| `postprocess.jsonl` | Keep / drop reason per induced edge |
| `final_nodes.jsonl` | Codes that appear in kept edges, with descriptions |
| `final_edges.jsonl` | Enriched kept edges |
| `final.jsonl` | Same rows as `final_edges.jsonl` |
| `run_summary.json` | Counts, filter knobs, model, artifact index |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

If `final.jsonl` is empty, the run exits with code 1.

## `pair_stats.jsonl`

Canonical unordered pair (`code1` ≤ `code2`) plus directed metrics. `12` is `code1→code2`; `21` is the reverse.

| Field | Type | Description |
|-------|------|-------------|
| `code1` / `code2` | string | Pair ids |
| `type1` / `type2` | string | `dx` / `rx` / `px` |
| `co_count_*` | int | Same-visit co-occurrence count |
| `P_co_*` | float | Laplace-smoothed co-visit conditional probability |
| `PMI_*` | float / null | Co-visit PMI |
| `p_co_*` | float | Chi-square p-value |
| `support_p_co_*` / `support_pmi_co_*` | int | Source-code support / joint support |
| `temp_count_*`, `P_temp_*`, `tPMI_*`, `p_temp_*`, `support_*_temp_*` | mixed | Next-visit analogues |
| `p_code1` / `p_code2` | float | Visit-level marginals |

## `filter_decisions.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `code1` / `code2` | string | Pair ids |
| `kept` | bool | Whether any directed signal passed |
| `reason` | string | Passing signal (`co12`, …) or concatenated fail reasons |
| `best_pmi` | float / null | Max available PMI / tPMI |

## `relation_raw.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `code1` / `code2` | string | Pair ids |
| `raw` | string | LLM response |
| `parse_ok` | bool | Whether relation JSON parsed |
| `predicted_relationship` | string | Type-constrained label |
| `KG_triple` | string[3] | `[head, relation, tail]` as returned by the LLM |
| `confidence` | int | 0–100 |
| `reasoning` | string | Short rationale |
| `stats` | object | Eight co-visit / temporal metrics |

## `postprocess.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `code1` / `code2` | string | Pair ids |
| `keep` | bool | Whether the edge survived |
| `reason` | string | `kept`, `parse_fail`, `invalid_label:…`, abstention label, `directionality`, or `low_confidence` |
| `relation` | string | Present on kept rows |

## `final_edges.jsonl` / `final.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `head` / `tail` | string | Possibly direction-repaired code ids |
| `relation` | string | Kept label |
| `confidence` | int | LLM confidence |
| `reasoning` | string | LLM rationale |
| `code1` / `code2` / `type1` / `type2` | string | Original pair |
| `P_co_*`, `PMI_*`, `P_temp_*`, `tPMI_*` | float / null | Evidence attached to the edge |
| `head_description` / `tail_description` | string | Node texts |
| `model` | string | Generator model id |
| `generated_at` | string | UTC timestamp |

## `final_nodes.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Code id |
| `type` | string | `dx` / `rx` / `px` |
| `name` | string | Catalog name |
| `p_code` | float | Visit-level marginal |
| `description` | string | LLM description, or catalog name on parse failure |
| `model` / `generated_at` | string | Provenance |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `patients` / `visits` / `codes` | int | Input sizes |
| `candidate_pairs` | int | All catalog pairs with stats |
| `filtered_pairs` | int | Pairs that passed statistical filters |
| `selected_pairs` | int | Pairs sent to the LLM after `max_pairs` |
| `raw_edges` | int | LLM relation attempts |
| `final_nodes` / `final_edges` | int | Graph size after post-process |
| `alpha`, `min_support`, `max_p_value`, `min_pmi`, `min_confidence` | number | Filter knobs used |
| `model` | string | Model id |
| `artifacts` | string[] | Artifact filenames listed by the runner |
