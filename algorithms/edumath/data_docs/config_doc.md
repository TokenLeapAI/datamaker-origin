# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`seeds`, `asdiv`, `targets`, and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `seeds` | path | Solved seed MWP JSONL |
| `asdiv` | path | ASDIV-style MWP JSONL; `solution` may be empty |
| `targets` | path | Grade / standard / topic JSONL for generation |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `gen_temperature` | float | MWP generation temperature (default / smoke YAML `1.0`) |
| `judge_temperature` | float | Solution, standards, and MaC judge temperature (default `0.0`) |
| `max_tokens` | int | Max generation tokens (default `1024`; smoke YAML `1536`) |
| `reasoning` | string | Loaded from YAML; chat calls currently send OpenRouter `reasoning.effort: none` |
| `fewshot_k` | int | Few-shot examples per generation (smoke YAML `2`) |
| `max_gen_attempts` | int | Format / duplicate retries per generation (smoke YAML `2`) |
| `interest` | string | Optional student-interest clause; empty skips stage 8 (smoke YAML `dinosaurs`) |
| `random_seed` | int | RNG seed for few-shot sampling (default `7`) |
