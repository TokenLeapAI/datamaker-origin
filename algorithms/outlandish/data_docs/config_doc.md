# Config keys (`quick.yaml`)

Paths are relative to the config file directory unless absolute. Output files are written under a fresh `output_dir/run-<timestamp>/` at run time.

`keywords` and `output_dir` are required. Other keys fall back to `lib/config.py` defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `keywords` | path | Keyword JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log basename placed in the run dir (default `run.log`) |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Chat temperature (default `0.8`) |
| `max_tokens` | int | Max generation tokens (default `180`) |
| `reasoning` | string | Loaded by config (default `none`); the chat call in `run.py` does not send it |
| `samples_per_keyword` | int | Generations per keyword × category (YAML `1`; code default `2`) |
| `categories` | list | Style labels filled into `prompts/generate.md` (default `real_fact`, `plausible_fiction`, `random_story`) |
