# Config keys (`quick.yaml`)

All keys are required. Paths are relative to the config file unless absolute. `dialogues_output`, `samples_output`, and `run_log` are basenames written under a fresh `output_dir/run-<timestamp>/`.

| Key | Type | Quick-run value | Meaning |
|-----|------|-----------------|---------|
| `corpus` | path | `../input_data/corpus.jsonl` | Raw documents |
| `output_dir` | path | `../output_data` | Parent of per-run dirs |
| `dialogues_output` | filename | `dialogues.jsonl` | Full conversations |
| `samples_output` | filename | `samples.jsonl` | Per-turn retrieval samples |
| `run_log` | filename | `run.log` | Timestamped run log name |
| `prompt_query_wo_history` | name | `query_wo_history` | Turn-1 Questioner prompt |
| `prompt_query_w_history` | name | `query_w_history` | Turn-2+ Questioner prompt |
| `prompt_response` | name | `response` | Responder prompt |
| `prompt_humanize` | name | `humanize` | Polisher prompt |
| `prompt_quality_edu` | name | `quality_edu` | Online quality + edu judge prompt |
| `chunk_size` | int | `400` | Recursive chunk char budget |
| `min_chunk_chars` | int | `80` | Length quality gate |
| `dedup_method` | str | `jaccard` | Near-dedup backend: `jaccard` (exact) or `minhash_lsh` |
| `dedup_jaccard_threshold` | float | `0.9` | Near-dup drop threshold (shared by both methods) |
| `minhash_num_perm` | int | `128` | MinHash permutations (used when `dedup_method=minhash_lsh`) |
| `min_quality` | str | `Medium` | Keep chunks ≥ this NVIDIA-style label |
| `min_edu_score` | int | `3` | Keep chunks with FineWeb-EDU-style score ≥ this |
| `cluster_size` | int | `3` | Docs per cluster |
| `max_clusters` | int | `2` | Cap clusters synthesized |
| `docs_per_query` | int | `3` | Docs shown to Questioner |
| `num_turns` | int | `2` | Q&A pairs per dialogue |
| `switch_ratio` | float | `0.0` | Fraction for hard topic switch |
| `min_response_chars` | int | `20` | Drop short Responder answers |
| `model` | str | `qwen/qwen3.5-flash-02-23` | Provider model id (OpenAI / OpenRouter / etc.) |
| `embedding_model` | str | `qwen/qwen3-embedding-8b` | Embedding model id (OpenAI / OpenRouter / etc.) |
| `quality_model` | str | `qwen/qwen3.5-flash-02-23` | Quality/edu scoring model id |
| `temperature` | float | `0.8` | Generation temperature |
| `top_p` | float | `0.95` | Nucleus sampling |
| `max_tokens` | int | `512` | Query/response max tokens |
| `humanize_max_tokens` | int | `64` | Polisher max tokens |
| `quality_max_tokens` | int | `64` | Quality/edu judge max tokens |
| `reasoning` | str/bool/null | `none` | Reasoning control; OpenRouter object or OpenAI `reasoning_effort` |
| `workers` | int | `1` | Reserved (sequential in quick run) |
| `random_seed` | int/null | `42` | RNG seed (`null` = random) |

# Eval config keys (`eval_quick.yaml`)

All keys required. Paths relative to the config file unless absolute.

| Key | Type | Quick-run value | Meaning |
|-----|------|-----------------|---------|
| `samples` | path | prior `samples.jsonl` | Synthesis samples to audit |
| `eval_output` | path | `../output_data/eval_mtr.json` | Summary + details JSON |
| `run_log` | path | `../output_data/eval_run.log` | Log basename (timestamped on run) |
| `prompt_judge_query_evidence` | name | `judge_query_evidence` | Query–Evidence Alignment |
| `prompt_judge_evidence_completeness` | name | `judge_evidence_completeness` | Discriminability |
| `prompt_judge_answer_faithfulness` | name | `judge_answer_faithfulness` | Answer Faithfulness |
| `prompt_judge_answer_quality` | name | `judge_answer_quality` | Answer Quality |
| `sample_size` | int/null | `null` | Subsample size (`null` = all) |
| `judge_models` | list[str] | 2 provider model ids | Ensemble judges |
| `judge_temperature` | float | `0.0` | Judge sampling temperature |
| `max_tokens` | int | `512` | Judge max tokens |
| `top_p` | float | `0.95` | Nucleus sampling |
| `reasoning` | str/bool/null | `none` | Reasoning control; OpenRouter object or OpenAI `reasoning_effort` |
| `random_seed` | int/null | `42` | Pool shuffle / subsample seed |
| `max_llm_retries` | int | `3` | Retries per judge call |
| `max_candidate_docs` | int | `3` | Completeness pool size |
