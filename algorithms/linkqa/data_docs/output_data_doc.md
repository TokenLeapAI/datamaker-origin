# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded_seeds.jsonl` | Stage 1 snapshot of seed QA |
| `annotated_seeds.jsonl` | Seeds plus KP, discipline, and difficulty labels |
| `kp_consolidation.json` | Edit-distance and co-occurrence clusters plus rename maps |
| `consolidated_seeds.jsonl` | Seeds after KP rename; at most 3 KPs |
| `kp_graph.json` | Nodes, co-occurrence edges, and `phi` seed lists |
| `sampled_paths.jsonl` | Hybrid KP walks with target discipline / difficulty |
| `seed_groups.jsonl` | Paths plus chosen `seed_ids` |
| `synth_raw.jsonl` | Parsed generations before refine |
| `synth_refined.jsonl` | Generations after answer refinement |
| `filter_decisions.jsonl` | Keep / drop reason per refined row |
| `final.jsonl` | Rows that passed quality and decontamination |
| `run_summary.json` | Counts, model, walk length, mix λ |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

If `final.jsonl` is empty, the run exits with code 1.

## `annotated_seeds.jsonl` / `consolidated_seeds.jsonl`

Original seed fields plus:

| Field | Type | Description |
|-------|------|-------------|
| `text` | string | Question plus optional `Answer:` line used for annotation |
| `kp` | string[] | Up to 3 knowledge points |
| `primary_discipline` | string | Primary discipline label |
| `secondary_discipline` | string | Secondary discipline label |
| `H_label` | string | `H0`–`H5` difficulty |

## `kp_graph.json`

| Field | Type | Description |
|-------|------|-------------|
| `nodes` | string[] | Sorted KP names |
| `edges` | object | Adjacency map of co-occurrence counts |
| `phi` | object | KP → seed id lists |
| `n_nodes` / `n_edges` | int | Graph size |

## `sampled_paths.jsonl` / `seed_groups.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `path_id` | string | `coverage-N` or `popularity-N` |
| `policy` | string | `coverage` or `popularity` |
| `path` | string[] | KP walk |
| `target_discipline` | string | Sampled discipline |
| `target_difficulty` | string | Sampled `H` label |
| `seed_ids` | string[] | Present on `seed_groups.jsonl` |

## `synth_raw.jsonl` / `synth_refined.jsonl` / `final.jsonl`

Essay rows use `question`, `solution`, `final_answer`. Multiple-choice rows use `question`, `options`, `answer_index`. Both include `type`, `level`, `path`, `seed_ids`, and `policy`. `synth_refined.jsonl` may include `refine_ok`. `final.jsonl` adds `model` and `generated_at`.

## `filter_decisions.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Generated item id |
| `keep` | bool | Whether the row survived |
| `reason` | string / null | `quality`, `10gram`, `semantic`, or `null` if kept |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `seeds` | int | Loaded seed count |
| `paths` | int | Sampled walk count |
| `groups` | int | Walks that received seeds |
| `synth_raw` / `refined` / `final` | int | Generation counts |
| `model` | string | Model id |
| `walk_length` | int | Walk length used |
| `mix_lambda` | float | Coverage mix used |
