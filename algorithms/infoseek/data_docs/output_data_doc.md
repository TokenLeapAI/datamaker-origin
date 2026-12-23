# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `trees.jsonl` | Research trees that passed hop and quality filters |
| `qa.jsonl` | QA pairs derived from kept trees |
| `rejected.jsonl` | Construction, hop-filter, and quality rejects. Created only when at least one row is rejected |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

This pipeline does not write `run_summary.json`.

## `qa.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `question` | string | Root question from the tree |
| `answer` | string | `root.entity`, or the root page title if entity is empty |
| `hop_num` | int | Number of recorded expansion states |
| `root_entity` | string | Same string as `answer` |
| `root_title` | string | Root page title |

## `trees.jsonl`

The Browser tree object after construction, plus:

| Field | Type | Description |
|-------|------|-------------|
| `root` | object | Root node (`entity`, `question`, `claims`, `children`, … as produced by the Browser) |
| `all_tree_states` | list | Successive root snapshots from each successful Browser update |
| `hop_num` | int | `len(all_tree_states)` |
| `root_title` | string | Root page title |
| `quality_analysis` | string | Judge `Analysis` / `analysis` text |
| `model` | string | Config `model` |
| `generated_at` | string | UTC ISO timestamp |

## `rejected.jsonl`

| Stage / reason | Extra fields |
|----------------|--------------|
| `construct` / `construction_failed` | `root_title` |
| `construct` / `missing_question` | `root_title`, `tree` |
| `hop_filter` / `hop_num_too_small` | `root_title`, `hop_num`, `tree` |
| `quality` / `quality_call_failed` | `root_title`, `question`, `error` |
| `quality` / `quality_fail` | `root_title`, `question`, `analysis` |
