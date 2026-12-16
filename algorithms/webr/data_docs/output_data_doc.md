# Output: IT pairs

Written under `output_dir/run-<timestamp>/it_pairs.jsonl`.

## Minimum fields

| Field | Type | Notes |
|-------|------|-------|
| `prompt_id` | string | `web_data_<i>` |
| `instruction` | string | User-side content (WI: webpage↔request concat; WR: request alone) |
| `response` | string | Assistant-side content (WI rewrite or WR refined answer) |
| `category` | string | `WI_all` / `WI_part` / `WR_all` / `WR_part` |
| `messages` | list | `[{role:user,...},{role:assistant,...}]` chat format |

## Extra fields (`--include-extra-fields`)

| Field | Type | Notes |
|-------|------|-------|
| `model` | string | Generator model id |
| `generated_at` | string | UTC ISO timestamp |
| `author` | string | Inferred persona |
| `webpage` | string | Section-truncated webpage used in synthesis |
| `webpage_id` | string | Source document id |
| `rollout_response` | string \| null | WR initial rollout only |

Also written: `run.log` in the same run directory.
