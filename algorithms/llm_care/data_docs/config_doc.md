# Config keys (`quick.yaml`)

Paths are relative to the config file directory unless absolute. Output files are written under a fresh `output_dir/run-<timestamp>/` at run time.

Required keys (no loader default): `conditions`, `ref_targets`, `criteria`, `output_dir`, `drafts_output`, `critiques_output`, `kept_output`, `run_log`, `prompt_generator`, `prompt_critic`, `prompt_adviser`, `prompt_reviser`, `prompt_corpus_reviser`, `condition_id`. Other keys fall back to `lib/config.py` defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `conditions` | path | Condition-id → diagnosis-name JSON map |
| `ref_targets` | path | Per-condition demographic targets JSON |
| `criteria` | path | JSON list of `[field, requirement]` pairs |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `drafts_output` | filename | Draft / corpus-revised JSONL name |
| `critiques_output` | filename | Critic / adviser / patch JSONL name |
| `kept_output` | filename | Refined EMR JSONL name |
| `run_log` | filename | Log file name |
| `prompt_generator` | stem | Prompt under `prompts/` |
| `prompt_critic` | stem | Prompt under `prompts/` |
| `prompt_adviser` | stem | Prompt under `prompts/` |
| `prompt_reviser` | stem | Prompt under `prompts/` |
| `prompt_corpus_reviser` | stem | Prompt under `prompts/` |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Generator chat temperature (default `0.4`); critic uses `0.0`, other stages `0.2` |
| `max_tokens` | int | Generator max tokens (default `1200`); critic `256`, adviser `400`, reviser `600` |
| `reasoning` | string | Loaded from YAML (default `none`); generator call site passes it, but `chat()` does not accept a `reasoning` argument |
| `condition_id` | string | Key into `conditions` / `ref_targets` (YAML `I63.900`) |
| `n_drafts` | int | Number of generator drafts (default `2`) |
| `max_refine_rounds` | int | Section refine rounds per draft (default `1`) |
| `max_criteria` | int | Prefix length of `criteria.json` to apply (default `3`) |
