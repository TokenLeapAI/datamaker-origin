# Config keys

Every YAML must list **all** keys for its pipeline (unknown/missing keys raise). Paths are relative to the config file unless absolute.

## Common LLM keys (all pipelines)

| Key | Type | Notes |
|-----|------|-------|
| `model` | string | e.g. `qwen/qwen3.5-flash-02-23` |
| `temperature` | float | |
| `top_p` | float | `(0, 1]` |
| `max_tokens` | int | `>= 1` |
| `reasoning` | bool/str/int/null/map | OpenRouter object or OpenAI `reasoning_effort` |
| `workers` | int | `>= 1` |
| `random_seed` | int/null | null → random at runtime |
| `output_dir` | path | parent of `run-<timestamp>/` |
| `run_log` | basename | e.g. `run.log` |

## `kb_qa_quick.yaml`

`documents`, `prompt_knowledge_cleaner`, `prompt_multihop_qa`, `prompt_multihop_qa_system`, `chunk_size`, `chunk_overlap`, `max_chunks`, `num_q` (+ common).

## `text_sft_quick.yaml`

`mode` (`condor`\|`seed`\|`filter`), `documents`, `corpus`, `sft_input`, `condor_tags`, optional pins `condor_topic` / `condor_domain` / `condor_theme` / `condor_task` (`null` = sample), `prompt_condor_question`, `prompt_condor_answer`, `prompt_condor_critique`, `prompt_condor_refine`, `prompt_alpagasus`, `prompt_sft_seed`, `num_samples` (`>= 3`), `use_task_diversity`, `apply_alpagasus`, `alpagasus_min_score`, `alpagasus_max_score`, `min_instruction_chars`, `min_output_chars` (+ common).

## `reasoning_quick.yaml`

`math_qa`, `prompt_math_difficulty`, `prompt_math_category`, `prompt_math_answer`, `require_gt_match` (+ common).

## `text2sql_quick.yaml`

`seed`, `prompt_text2sql_prompt`, `prompt_text2sql_cot`, `db_engine` (+ common).

## `agentic_rag_quick.yaml`

`rag_docs`, `prompt_rag_identifier`, `prompt_rag_conclusion`, `prompt_rag_question`, `prompt_rag_clean_qa`, `prompt_rag_answer`, `prompt_rag_recall_score`, `prompt_rag_golden_doc_answer`, `max_question`, `max_per_task`, `compute_token_f1` (+ common).
