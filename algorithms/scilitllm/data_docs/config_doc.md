# Config keys (`quick.yaml`)

Paths are relative to the config file directory unless absolute. Output files are written under a fresh `output_dir/run-<timestamp>/` at run time.

`documents`, `tasks`, and `output_dir` are required. Other keys fall back to `lib/config.py` defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `documents` | path | Scientific excerpt JSONL |
| `tasks` | path | Task-name JSONL used round-robin during instruction synthesis |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log basename placed in the run dir (default `run.log`) |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Instruction-synthesis temperature (default `0.5`). Cleanup and quality calls hard-code `0.0` |
| `max_tokens` | int | Max tokens for cleanup and instruction calls (default `256`). Quality calls hard-code `8` |
| `reasoning` | string | Loaded by config (default `none`); the chat call in `run.py` does not send it |
| `keep_ratio` | float | Fraction of scored docs taken as the CPT top slice (default `0.75`) |
| `min_score` | float | Minimum quality score among that top slice (YAML `3`; code default `4`) |
| `instructions_per_doc` | int | `{n}` filled into `prompts/instruct.md` (YAML `1`; code default `2`) |
| `dedup_threshold` | float | Drop an instruction if Levenshtein similarity to a kept one is ≥ this value (YAML `0.9`; code default `0.85`) |
