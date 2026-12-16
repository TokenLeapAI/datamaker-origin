# Output data

Each run writes under `io_data/output_data/run-YYYYMMDD-HHMMSS/`.

## `trees.jsonl`

Full research-tree records (`root`, `all_tree_states`, `hop_num`, quality metadata).

## `qa.jsonl`

| Field | Notes |
|-------|-------|
| `question` | Natural-language HCSP question |
| `answer` / `root_entity` | Root entity title |
| `hop_num` | Number of recorded tree states |

## `rejected.jsonl`

Construction failures, hop-filter rejects, and quality Failures.
