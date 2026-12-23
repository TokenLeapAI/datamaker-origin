# Config keys (`quick.yaml`)

Paths are relative to the config file directory unless absolute. Output files are written under a fresh `output_dir/run-<timestamp>/` at run time.

`documents` and `output_dir` are required. Other keys fall back to `lib/config.py` defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `documents` | path | Input document JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log basename placed in the run dir (default `run.log`) |
| `ref_fraction` | float | Fraction of docs sampled into the reference split (default `0.25`) |
| `selection_rate` | float | Fraction of the train split kept after banding (default `0.5`) |
| `criterion` | string | `low`, `medium`, or `high` perplexity band (default `low`) |
| `seed` | int | RNG seed for the reference split (default `42`) |
