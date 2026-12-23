# Output data

Each synthesis run creates `io_data/output_data/run-<timestamp>/`.

| File | Description |
|------|-------------|
| `examples.jsonl` | AirQA-style examples from Explorer + Tracker |
| `sharegpt_instructions.jsonl` | Sliding-window ShareGPT conversations from Actor trajectories |
| `run.log` | Stage-level progress, counts, and recoverable failures |

## `examples.jsonl`

Minimum fields always written:

| Field | Type | Description |
|-------|------|-------------|
| `uuid` | string | Example id |
| `question` | string | Natural-language question |
| `answer_format` | string | Expected answer format |
| `tags` | list[str] | AirQA tags (`single` / `retrieval` / `table` / …) |
| `anchor_pdf` | list[str] | Anchor paper uuid(s) |
| `reference_pdf` | list[str] | Reference paper uuid(s); empty on the quick path |
| `conference` | list | Conference constraints; often empty |
| `evaluator` | object | `{eval_func, eval_kwargs}` |
| `annotator` | string | Model id used as annotator |
| `context` | string | Explorer context (empty for retrieval / multiple) |
| `answer` | any | Gold answer |

With `--include-extra-fields`:

| Field | Type | Description |
|-------|------|-------------|
| `mode` | string | Synthesis mode |
| `explore_func` | string | Explorer function used |
| `from` | list[str] | Source example uuids (multiple-merge only) |
| `model` | string | Generator model id |
| `generated_at` | string | UTC ISO timestamp |

## `sharegpt_instructions.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | `{example_uuid}-w{window_index}` |
| `example_uuid` | string | Parent example uuid |
| `conversations` | list[object] | ShareGPT turns |
| `conversations[].from` | string | `human` or `gpt` |
| `conversations[].value` | string | Turn text (instruction, Thought/Action, or observation) |
| `window_index` | int | 0-based window index over gpt-ending slices |
| `ended_valid` | bool | Whether the window’s last gpt action was valid |
| `model` | string | Actor model id |
| `generated_at` | string | UTC ISO timestamp |

Windows ending on an invalid action are dropped.

## `run.log`

Stage-level progress, counts, and recoverable failures.

## Grading outputs (`eval-<timestamp>/`)

| File | Description |
|------|-------------|
| `scores.jsonl` | Per-uuid scores |
| `evaluation.txt` | Tag / overall accuracy table |
| `run.log` | Grade progress |

### `scores.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `uuid` | string | Gold / pred uuid |
| `score` | float/null | Evaluator score; `null` when skipped |
| `skipped` | bool | True when `objective_only` skips an LLM evaluator |
| `reason` | string | Present on skipped rows (`objective_only:…`) |
| `eval_func` | string | Evaluator name |
| `pred` | any | Predicted answer that was scored |
