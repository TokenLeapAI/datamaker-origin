# Config keys (`quick.yaml`)

Paths are relative to the config file directory unless absolute. Output files are written under a fresh `output_dir/run-<timestamp>/` at run time.

`documents`, `downstream`, and `output_dir` are required. Other keys fall back to `lib/config.py` defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `documents` | path | Pretraining corpus JSONL |
| `downstream` | path | Downstream guide JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log basename placed in the run dir (default `run.log`) |
| `model` | string | Provider model id for proxy scoring (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Chat temperature (default `0.0`) |
| `max_tokens` | int | Max generation tokens for the score reply (default `16`) |
| `reasoning` | string | Loaded by config (default `none`); the chat call in `run.py` does not send it |
| `proxy_fraction` | float | Fraction of corpus docs sampled for proxy scoring (default `0.5`; at least 2 docs) |
| `selection_ratio` | float | Fraction of scored docs kept by Gumbel-Top-K (default `0.5`) |
| `gumbel_tau` | float | Gumbel noise scale (default `0.1`) |
| `seed` | int | RNG seed for proxy sampling and Gumbel-Top-K (default `42`) |
