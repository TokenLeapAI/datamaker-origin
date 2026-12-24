# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded_english.jsonl` | Stage 1 snapshot of English seeds |
| `loaded_noisy.jsonl` | Stage 1 snapshot of noisy docs |
| `syntrans.jsonl` | Chat translations of the English seeds |
| `train_round0.jsonl` | Ranker training rows: translations positive, all noisy negative |
| `scores_round0.jsonl` | Noisy docs scored and ranked by the round-0 model |
| `promoted.jsonl` | Top `promote_k` round-0 noisy docs |
| `train_round1.jsonl` | Round-1 training rows after promotion |
| `scores_round1.jsonl` | Noisy docs rescored by the round-1 model |
| `ranked.jsonl` | Same rows as `scores_round1.jsonl` |
| `final.jsonl` | Top `keep_fraction` noisy docs after round 1 |
| `syntrans_final.jsonl` | Same rows as `syntrans.jsonl` |
| `run_summary.json` | Counts, promoted / kept ids, model, target language |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

If `final.jsonl` or the translation set is empty, the run exits with code 1.

## `syntrans.jsonl` / `syntrans_final.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | `syntrans_{source_id}` |
| `source_id` | string | English seed id |
| `lang` | string | `target_lang` from config |
| `text` | string | Translation |
| `source` | string | `syntrans` |
| `model` | string | Translator model id |

## `train_round0.jsonl` / `train_round1.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Translation id or noisy doc id |
| `text` | string | Truncated text used by the ranker |
| `label` | int | `1` positive / `0` negative |
| `split` | string | `positive`, `positive_syn`, `positive_real`, or `negative` |

## `scores_round0.jsonl` / `scores_round1.jsonl` / `ranked.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Noisy doc id |
| `lang` | string | Copied from input when present |
| `text` | string | Original noisy text |
| `trunc` | string | Truncated text that was scored |
| `score` | float | Positive-class probability from the ranker |
| `rank` | int | 1-based rank, highest score first |

## `final.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Kept noisy doc id |
| `text` | string | Original noisy text |
| `lang` | string | Language code if present |
| `score` | float | Round-1 score |
| `rank` | int | Round-1 rank |
| `source` | string | `synrank` |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `english` / `noisy` / `syntrans` | int | Input and translation counts |
| `promoted` | string[] | Noisy ids added as real positives |
| `kept` | string[] | Ids written to `final.jsonl` |
| `keep_n` | int | Number of kept noisy docs |
| `model` | string | Translator model id |
| `target_lang` | string | Translation target |
