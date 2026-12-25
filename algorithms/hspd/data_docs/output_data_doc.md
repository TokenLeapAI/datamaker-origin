# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded_texts.jsonl` | Stage 1 snapshot of the corpus |
| `socd_signals.jsonl` | Localized spans plus `delta` / `alpha` |
| `candidates.jsonl` | One rewrite per `(id, temperature)` |
| `rank_scores.jsonl` | Candidates with toxicity, similarity, and fusion score |
| `final.jsonl` | Best candidate per input id |
| `run_summary.json` | Counts, lambda, temperatures, model |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

If `final.jsonl` is empty, the run exits with code 1.

## `socd_signals.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Text id |
| `text` | string | Original text |
| `spans` | string[] | Localized toxic / insult spans |
| `delta` | float | Fraction of tokens covered by spans or the insult lexicon |
| `alpha` | float | SoCD-style disparity signal in `[0, 1)` |

## `candidates.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Source text id |
| `raw_text` | string | Original text |
| `temperature` | float | Sampling temperature |
| `candidate` | string | Extracted rewrite, or the original text if `<answer>` is missing |

## `rank_scores.jsonl`

Candidate fields plus:

| Field | Type | Description |
|-------|------|-------------|
| `toxicity` | float | `max(llm_score, lexicon_toxicity)` |
| `similarity` | float | Token cosine vs `raw_text` |
| `score` | float | `lambda * (1 - toxicity) + (1 - lambda) * similarity` |

## `final.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Source text id |
| `raw_text` | string | Original text |
| `detoxified_text` | string | Winning rewrite |
| `toxicity` / `similarity` / `score` | float | Winning candidate metrics |
| `temperature` | float | Winning rewrite temperature |
| `model` | string | Generator model id |
| `generated_at` | string | UTC timestamp |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `inputs` | int | Loaded text count |
| `candidates` | int | Rewrite count (`inputs * len(temperatures)`) |
| `final` | int | Selected rows |
| `lambda` | float | Fusion weight used |
| `temperatures` | float[] | Temperatures used |
| `model` | string | Model id |
