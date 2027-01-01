# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded_questions.jsonl` | Stage 1 snapshot of questions |
| `loaded_respondents.jsonl` | Stage 1 snapshot of respondents |
| `filter_decisions.jsonl` | Keep / drop reason per `qkey` |
| `kept_questions.jsonl` | Questions that passed filters |
| `refined_questions.jsonl` | Kept questions plus `refined_question` |
| `distributions.jsonl` | Weighted group distributions before dedup |
| `dedup_decisions.jsonl` | Keep / duplicate decisions after refinement |
| `split.jsonl` | Distributions for unique questions, with `split` |
| `final.jsonl` | BIO-steered export rows |
| `run_summary.json` | Load / keep / unique / train / eval counts |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

## `final.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `qkey` | string | Question key |
| `attribute` / `group` | string | Subpopulation axis and value |
| `input_prompt` | string | Steering text plus lettered MCQ |
| `output_dist` | float[] | Normalized distribution over non-`Refused` options |
| `options` | string[] | Options aligned with `output_dist` |
| `split` | string | `train` or `eval` |
| `survey` | string | Source survey |

`refusal_rate` is written on `distributions.jsonl` and `split.jsonl`, then dropped from `final.jsonl`.
