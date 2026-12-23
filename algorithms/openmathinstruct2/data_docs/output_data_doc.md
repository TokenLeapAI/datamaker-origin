# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `kept.jsonl` | Solution-aug rows for seeds, plus question-aug rows that survived decontam and majority vote |
| `filtered.jsonl` | Augmented questions dropped for `decontam` or `no_answer` |
| `run_summary.json` | End-of-run counts (`seeds`, `kept`) |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

## `kept.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | `{seed_id}_sol` or `{seed_id}_new` |
| `question` | string | Seed question or augmented question |
| `solution` | string | Model solution text |
| `answer` | string / null | Seed gold answer (`solution_aug`) or majority parsed answer (`question_aug`) |
| `source` | string | `solution_aug` or `question_aug` |

## `filtered.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `question` | string | Augmented question text |
| `reason` | string | `decontam` or `no_answer` |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `seeds` | int | Input seed count |
| `kept` | int | Kept row count (solution-aug + question-aug) |
