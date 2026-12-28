# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded_posts.jsonl` | Stage 1 input snapshot |
| `filter_decisions.jsonl` | Votes, sentence count, threshold, keep flag, drop reason |
| `filtered_posts.jsonl` | Kept posts plus `top_answer` |
| `statements_raw.jsonl` | Raw question / answer decomposition text |
| `statements.jsonl` | Parsed statements and graph nodes |
| `graphs_raw.jsonl` | Raw graph and background-edge LLM text |
| `graphs.jsonl` | Nodes and edges |
| `traversals.jsonl` | Traversal trace and turn count |
| `final.jsonl` | Generated dialogs |
| `run_summary.json` | Load / filter / graph / final counts, vote threshold, model, stop settings |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

If `final.jsonl` is empty, the run exits with code 1.

## Graph node / edge

| Field | Type | Description |
|-------|------|-------------|
| `nodes[].id` | int | Node id |
| `nodes[].text` | string | Atomic statement |
| `nodes[].type` | string | `question`, `claim`, `background`, `belief`, … |
| `edges[].src` / `dst` | int | Directed precedence edge |
| `edges[].rel` | string | Relation label such as `Answer`, `Background`, `Result` |

## Dialog turn

| Field | Type | Description |
|-------|------|-------------|
| `speaker` | string | `User` or `Assistant` |
| `text` | string | Turn text |
| `node_ids` | int[] | Graph nodes realized in the turn; clarifying asides may use an empty list |

## `final.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `post_id` | string | Source post id |
| `turns` | object[] | Multi-turn transcript |
| `graph` | object | Graph used for traversal |
| `model` / `generated_at` | string | Provenance |
