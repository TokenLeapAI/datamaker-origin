# Output data

Each run writes under `io_data/output_data/run-<timestamp>/`.

## `medsyn_vqa.jsonl`

Minimum fields:

| Field | Type |
|-------|------|
| `id` | string |
| `question` | string |
| `options` | object A–E |
| `answer` | `A`…`E` |
| `image_paths` | list[str] |
| `caption` | list[str] |
| `context` | list[list[str]] |
| `verify_pass` | bool |
| `verify_score` | float or null |

With `--include-extra-fields`: `model`, `generated_at`, `rubric_verification`, `verify_fail_reasons`, `answer_remap`, labels.

## `completion.jsonl`

| Field | Type |
|-------|------|
| `prompt` | string (caption + question + options) |
| `completion` | string (answer letter) |

## `run.log`

Stage-level progress log (DEBUG on file, INFO on console). With `--print-llm-io`, full LLM I/O is also written here.
