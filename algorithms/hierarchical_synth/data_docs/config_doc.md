# Config keys

All keys are required. Paths are resolved relative to the config file directory unless absolute. Output basenames are placed under a new `output_dir/run-<timestamp>/` each run.

| Key | Type | Purpose |
|-----|------|---------|
| `documents` | path | Seed JSONL of long documents |
| `output_dir` | path | Parent directory for per-run output folders |
| `per_doc_output` | filename | Per-document summaries + QA pools JSONL basename |
| `conversations_output` | filename | Multi-document conversation JSONL basename |
| `run_log` | filename | Run log basename |
| `small_chunk_tokens` | int ≥ 1 | Small-chunk size (paper 4K; whitespace-token stand-in) |
| `medium_chunk_tokens` | int ≥ small | Medium-chunk size (paper 12K) |
| `summary_word_limit_small` | int ≥ 1 | `{word_limit}` for small-chunk summarization |
| `summary_word_limit_medium` | int ≥ 1 | Medium-chunk summarization word limit |
| `summary_word_limit_global` | int ≥ 1 | Full-document summarization word limit |
| `n_hierarchical_questions` | int ≥ 0 | Algorithm 1 loop count per document |
| `n_diverse_questions` | int ≥ 0 | Diverse QA count per document |
| `n1` | int ≥ 0 | Hierarchical + diverse QAs taken per document (Sec 3.2) |
| `n2` | int ≥ 0 | Diverse QAs from previously visited documents |
| `n3` | int ≥ 0 | Hierarchical follow-ups when revisiting a prior document |
| `revisit_prob` | float 0–1 | Probability of revisiting each previous document |
| `multi_hop_prob` | float 0–1 | Chance of a multi-hop QA after each hierarchical step |
| `model` | str | Provider model id (OpenAI / OpenRouter / etc.) |
| `temperature` | float | LLM temperature |
| `max_tokens` | int ≥ 1 | Generation budget |
| `reasoning` | null / bool / str / int / map | Reasoning control; OpenRouter object or OpenAI `reasoning_effort` |
| `workers` | int ≥ 1 | Thread pool size for per-document work |
| `seed` | int ≥ 0 | RNG seed for SelectContext / sampling |

## Prompt names

Resolved under `prompts/` (not configured by path in YAML):

- `summarize`
- `hierarchy_aware`
- `specific_detail`
- `multi_hop`
- `diverse_temporal`, `diverse_character`, `diverse_complex`, `diverse_theme`, `diverse_compare`, `diverse_cause_effect`, `diverse_hypothetical`, `diverse_interpretation`, `diverse_detail_oriented`, `diverse_perspectives`
