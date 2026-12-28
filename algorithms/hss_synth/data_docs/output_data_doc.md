# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded_docs.jsonl` | Stage 1 input snapshot |
| `sampled_docs.jsonl` | Documents kept after source sampling |
| `filter_decisions.jsonl` | Source and heuristic keep / drop reasons |
| `heuristic_docs.jsonl` | Documents kept after length, language, quality, and near-dup filters |
| `domain_labels.jsonl` | Domain, confidence, and raw classifier text |
| `hss_docs.jsonl` | Documents in the 14 HSS domains |
| `quality_scores.jsonl` | Rubric object, weighted score, keep flag, genre |
| `seed_candidates.jsonl` | Documents that passed seed thresholds |
| `refined_raw.jsonl` | Refined seed text |
| `judge_scores.jsonl` | Refinement-judge score and keep flag |
| `seed_docs.jsonl` | Curated seeds with `seed_text` |
| `instructions.jsonl` | Backtranslated instruction and persona |
| `reverse_answers.jsonl` | Reverse answers, including retries |
| `qa_checks.jsonl` | Alignment score, reason, keep flag |
| `aligned_pairs.jsonl` | Seeds whose reverse instruction passed QA |
| `final.jsonl` | Teacher-forced SFT pairs |
| `run_summary.json` | Stage counts, model, artifact list |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

If `final.jsonl` is empty, the run exits with code 1.

## `final.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `doc_id` | string | Source document id |
| `domain` | string | HSS domain |
| `genre` | string | Genre from the quality rater |
| `instruction` | string | Backtranslated task instruction |
| `persona` | string | Backtranslated persona |
| `prompt` | string | `persona` and `instruction` joined for SFT |
| `response` | string | Teacher-forced answer conditioned on the seed document |
| `seed_text` | string | Refined seed document |
| `model` / `generated_at` | string | Provenance |

HSS domains: Philosophy, Economics, Law, Politics, Sociology, Health and Nursing, Geography, Education, Sports, Literature, History, Management, Arts, Psychology.
