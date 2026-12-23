# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `seeds.jsonl` | Stage 1 snapshot of seed rows (input schema, without `score` / `source`) |
| `filtered.jsonl` | Short corpus rows and low-scoring candidates |
| `candidates.jsonl` | Every scored backtranslation candidate |
| `kept.jsonl` | Seeds plus candidates with `score >= min_score` |
| `run_summary.json` | End-of-run counts |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

`filtered.jsonl` is created only when at least one row is rejected. `candidates.jsonl` is created only when at least one segment survives the length filter.

## `candidates.jsonl` / kept backtranslation rows

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Corpus segment id |
| `instruction` | string | Model-written instruction (stripped reply) |
| `output` | string | Original segment `text` |
| `score` | float | Parsed `SCORE: <n>`, or `0` if the reply did not match |
| `source` | string | Always `backtranslation` |

## `kept.jsonl` seed rows

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Seed id |
| `instruction` | string | Seed instruction |
| `output` | string | Seed output |
| `score` | int | Always `5` |
| `source` | string | Always `seed` |

## `filtered.jsonl`

Short rows keep the corpus fields plus `reason: short`.

Low-score candidates keep the candidate fields plus `reason: low_score`.

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `seeds` | int | Seed count |
| `segments` | int | Corpus rows that passed `min_words` |
| `kept` | int | Rows written to `kept.jsonl` |
