# Output data

Each run creates `io_data/output_data/run-<timestamp>/`.

## `examples.jsonl`

AirQA-style examples from Explorer+Tracker:

- `uuid`, `question`, `answer_format`, `tags`
- `anchor_pdf`, `reference_pdf`, `conference`
- `evaluator` (`eval_func`, `eval_kwargs`)
- `annotator`, `context`, `answer`

## `sharegpt_instructions.jsonl`

Sliding-window ShareGPT conversations from Actor trajectories:

- `id`, `example_uuid`, `conversations` (`from` ∈ {human, gpt})
- `window_index`, `ended_valid`, `model`, `generated_at`

Windows ending on an invalid action are dropped.

## `run.log`

Stage-level progress, counts, and recoverable failures.

## Grading outputs (`eval-<timestamp>/`)

- `scores.jsonl` — per-uuid `{uuid, score, skipped, eval_func, pred}`
- `evaluation.txt` — tag / overall accuracy table
- `run.log` — grade progress
