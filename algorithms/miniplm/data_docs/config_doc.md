# Config keys (`quick.yaml`)

Paths are relative to the config file directory unless absolute. Output files are written under a fresh `output_dir/run-<timestamp>/` at run time.

`documents` and `output_dir` are required. Other keys fall back to `lib/config.py` defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `documents` | path | Input document JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `loaded_output` | filename | Snapshot JSONL name (default `loaded_docs.jsonl`) |
| `d_ref_output` | filename | Reference-subset JSONL name (default `d_ref.jsonl`) |
| `scores_output` | filename | Per-doc score JSONL name (default `scores.jsonl`) |
| `kept_output` | filename | Kept JSONL name (default `kept.jsonl`) |
| `filtered_output` | filename | Filtered JSONL name (default `filtered.jsonl`) |
| `run_log` | filename | Log file name (default `run.log`) |
| `prompt_teacher` | stem | Prompt under `prompts/` (default `teacher_score`) |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Chat temperature (default `0.0`) |
| `max_tokens` | int | Max generation tokens (default `16`) |
| `reasoning` | string | Loaded from YAML (default `none`); current chat call does not send it to the API |
| `sampling_ratio` | float | Top fraction of eligible non-ref pool (paper `α`; default `0.5`) |
| `ref_fraction` | float | Fraction sampled into `D_ref` (default `0.25`) |
| `seed` | int | RNG seed for the `D_ref` sample (default `42`) |
