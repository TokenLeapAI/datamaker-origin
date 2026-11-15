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
| `chunk_size` | int | `400` | Recursive chunk char budget |
| `min_chunk_chars` | int | `80` | Length quality gate |
| `dedup_jaccard_threshold` | float | `0.9` | Near-dup drop threshold |
| `cluster_size` | int | `3` | Docs per cluster |
| `max_clusters` | int | `2` | Cap clusters synthesized |
| `docs_per_query` | int | `3` | Docs shown to Questioner |
| `num_turns` | int | `2` | Q&A pairs per dialogue |
| `switch_ratio` | float | `0.0` | Fraction for hard topic switch |
| `min_response_chars` | int | `20` | Drop short Responder answers |
| `model` | str | `qwen/qwen3.5-flash-02-23` | Provider model id (OpenAI / OpenRouter / etc.) |
| `temperature` | float | `0.8` | Generation temperature |
| `top_p` | float | `0.95` | Nucleus sampling |
| `max_tokens` | int | `512` | Query/response max tokens |
| `humanize_max_tokens` | int | `64` | Polisher max tokens |
| `reasoning` | null/bool/str/int/map | `none` | Reasoning control; OpenRouter object or OpenAI `reasoning_effort` |
| `workers` | int | `1` | Reserved (sequential in quick run) |
| `random_seed` | int/null | `42` | RNG seed (`null` = random) |
