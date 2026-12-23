# Config keys (`quick.yaml`)

Paths are relative to the config file directory unless absolute. Output files are written under a fresh `output_dir/run-<timestamp>/` at run time.

Required keys (no loader default): `documents`, `output_dir`, `scores_output`, `askllm_kept_output`, `density_kept_output`, `run_log`, `prompt_ask`. Other keys fall back to `lib/config.py` defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `documents` | path | Input document JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `scores_output` | filename | Per-doc Ask-LLM and Density score JSONL name |
| `askllm_kept_output` | filename | Ask-LLM kept JSONL name |
| `density_kept_output` | filename | Density kept JSONL name |
| `run_log` | filename | Log file name |
| `prompt_ask` | stem | Prompt under `prompts/` (YAML `ask_llm`) |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Chat temperature (default `0.0`) |
| `max_tokens` | int | Max generation tokens (default `8`) |
| `reasoning` | string | Loaded from YAML (default `none`); current chat call does not send it to the API |
| `askllm_keep_ratio` | float | Fraction of docs kept by Ask-LLM score (default `0.5`) |
| `density_keep_ratio` | float | Fraction of docs kept by inverse-density sampling (default `0.5`) |
| `density_bandwidth` | float | RBF bandwidth for bag-of-words density (default `0.5`) |
