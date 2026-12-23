# Config keys (`quick.yaml`)

All keys are required. Paths are relative to the config file unless absolute. Output filenames are basenames placed under `output_dir/run-<timestamp>/`.

| Key | Type | Quick value | Notes |
|-----|------|-------------|-------|
| `documents` | path | `../input_data/documents.jsonl` | Domain corpus |
| `demo_examples` | path \| null | `../input_data/demo_examples.jsonl` | Few-shot demos |
| `output_dir` | path | `../output_data` | Parent of run dirs |
| `passages_output` | filename | `passages.jsonl` | Chunk export |
| `initial_output` | filename | `initial.jsonl` | Post-vote initial set |
| `solved_output` | filename | `solved.jsonl` | score = 1.0 |
| `learnable_output` | filename | `learnable.jsonl` | 0 < score < 1 |
| `unsolved_output` | filename | `unsolved.jsonl` | score = 0.0 |
| `run_log` | filename | `run.log` | Per-run log |
| `task_name` | str | `gsm8k_local` | Prefix for ids |
| `domain` | str | `mathematics` | Merged into keywords |
| `task_instruction` | str | (math word problems) | Generation goal |
| `input_instruction` | str | … | Input format guidance |
| `output_instruction` | str | … | Output format guidance |
| `answer_tag` | str | `####` | Final-answer marker |
| `answer_instruction` | str | `Output your final answer after ####` | Appended to output instr |
| `num_samples` | int | `2` | Generated QA count |
| `chunk_size` | int | `256` | Upstream 512 |
| `chunk_overlap` | int | `40` | Upstream 50 |
| `max_chunks` | int | `6` | Cap passages |
| `top_k` | int | `3` | BM25 passages |
| `passage_char_limit` | int | `1024` | Truncate context in prompt |
| `prompt_keyword_extraction` | str | `keyword_extraction` | `prompts/keyword_extraction.md` |
| `prompt_pattern_generation` | str | `pattern_generation` | `prompts/pattern_generation.md` |
| `prompt_sample_generation` | str | `sample_generation` | `prompts/sample_generation.md` |
| `prompt_harder_sample` | str | `harder_sample` | `prompts/harder_sample.md` |
| `prompt_simpler_sample` | str | `simpler_sample` | `prompts/simpler_sample.md` |
| `prompt_llm_judge_comparison` | str | `llm_judge_comparison` | `prompts/llm_judge_comparison.md` |
| `model` | str | `qwen/qwen3.5-flash-02-23` | Generator |
| `base_model` | str | same | Difficulty scorer |
| `generation_temperature` | float | `1.0` | Sample gen |
| `vote_temperature` | float | `0.7` | Majority vote draws |
| `inference_temperature` | float | `0.0` | Binary eval |
| `scoring_temperature` | float | `1.2` | Pass@n |
| `harder_temperature` | float | `1.1` | Rewrite harder |
| `easier_temperature` | float | `0.9` | Rewrite easier |
| `max_tokens` | int | `512` | Cap |
| `top_p` | float | `0.95` | Nucleus |
| `reasoning` | str\|bool\|… | `none` | Reasoning control; OpenRouter object or OpenAI `reasoning_effort` |
| `vote_n` | int | `2` | Majority vote draws |
| `scoring_n` | int | `2` | Pass@n draws |
| `numeric_tolerance` | float\|null | `0.001` | Exact-match numeric eps |
| `comparison_method` | str | `exact_match` | or `llm_judge` |
| `enable_translation` | bool | `false` | No-op if true (out of scope) |
| `workers` | int | `1` | Sequential only |
| `random_seed` | int\|null | `42` | Shuffle / vote tie-break |
