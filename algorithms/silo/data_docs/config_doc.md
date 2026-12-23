# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`documents` and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `documents` | path | Input document JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `allowed_licenses` | string[] | Exact `license` values to keep (default `public_domain`, `permissive`, `attribution`) |
| `ngram_n` | int | Word n-gram size for Jaccard dedup (default `3`) |
| `dedup_jaccard` | float | Drop a later licensed doc if Jaccard vs any earlier kept set is ≥ this (default `0.8`) |
| `rare_domain_threshold` | float | If a kept domain’s document fraction is **strictly below** this, apply `upsample` (default `0.2`) |
| `upsample` | float | `sample_weight` written on rare-domain rows (default `2.0`) |

Smoke `quick.yaml` sets `rare_domain_threshold: 0.25`. The fixture’s smallest kept domain fraction is also `0.25`, so the rare-domain branch does not fire.
