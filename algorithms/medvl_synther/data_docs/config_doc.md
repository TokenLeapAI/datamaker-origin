# Config keys (`quick.yaml`)

| Key | Type | Meaning |
|-----|------|---------|
| `figures` | path | Biomedica-style figure JSONL |
| `eval_stems` | path | Mock eval question stems for light decontam |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `vqa_output` | filename | MedSynVQA JSONL name inside run dir |
| `completion_output` | filename | Completion JSONL name |
| `run_log` | filename | Log file name |
| `prompt_generate_mcq` | str | Prompt template key (`generate_mcq`) |
| `prompt_verify_mcq` | str | Prompt template key (`verify_mcq`) |
| `max_samples` | int | Max figures kept after label filter |
| `min_score` | float | Acceptance threshold τ (paper 0.9670) |
| `require_pass` | bool | Require all essential rubric titles full score |
| `decontam_overlap` | float | Token-overlap threshold vs eval stems |
| `ignore_image` | bool | If true, text-only LLM calls (no image parts) |
| `model` | str | Provider model id (OpenAI / OpenRouter / etc.; prefer a VLM) |
| `generate_temperature` | float | Generator sampling temperature |
| `verify_temperature` | float | Verifier sampling temperature |
| `generate_max_tokens` | int | Generator max tokens |
| `verify_max_tokens` | int | Verifier max tokens |
| `reasoning` | null/bool/str/int/map | Reasoning control; OpenRouter object or OpenAI `reasoning_effort` |
| `workers` | int | Thread pool size for per-figure synthesis |
| `random_seed` | int/null | RNG seed |
