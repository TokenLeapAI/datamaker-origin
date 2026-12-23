# Config keys (`quick.yaml`)

Paths are relative to the config file directory unless absolute. Output files are written under a fresh `output_dir/run-<timestamp>/` at run time.

Required keys (no loader default): `documents`, `output_dir`, `annotations_output`, `kept_output`, `filtered_output`, `run_log`, `tau_dclm`, `tau_cosmo`, `readability_key_categories`, `readability_other`, `tpc_key_low`, `tpc_key_high`, `tpc_other_low`, `tpc_other_high`. Other keys fall back to `lib/config.py` defaults if omitted.

YAML thresholds for the quality / readability / TokensPerChar keys match paper Table 11. `dedup_min_tokens` is lowered for the short fixture (paper length threshold is 50).

| Key | Type | Description |
|-----|------|-------------|
| `documents` | path | Input web document JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `annotations_output` | filename | Per-doc annotation JSONL name |
| `kept_output` | filename | Kept JSONL name |
| `filtered_output` | filename | Filtered JSONL name |
| `run_log` | filename | Log file name |
| `dedup_min_tokens` | int | Minimum whitespace-token length to fingerprint (default `50`; YAML `20`) |
| `tau_dclm` | float | Keep if `phi_dclm` is strictly greater than this (YAML `0.002`) |
| `tau_cosmo` | float | Keep if `phi_cosmo` is strictly greater than this (YAML `0.03`) |
| `readability_key_categories` | float | McAlpine-EFLAW upper bound for key categories (YAML `70`) |
| `readability_other` | float | McAlpine-EFLAW upper bound for other categories (YAML `30`) |
| `tpc_key_low` | float | TokensPerChar lower bound for key categories (YAML `0.10`) |
| `tpc_key_high` | float | TokensPerChar upper bound for key categories (YAML `0.50`) |
| `tpc_other_low` | float | TokensPerChar lower bound for other categories (YAML `0.22`) |
| `tpc_other_high` | float | TokensPerChar upper bound for other categories (YAML `0.28`) |
| `key_categories` | list[string] | Categories that use the key readability / TPC bands (default `[]`; YAML lists `science`, `education`, `technology`, `medical`) |
| `use_llm_quality` | bool | Loaded (default `false`); current `run.py` does not branch on this flag |
| `model` | string | Loaded (default `qwen/qwen3.5-flash-02-23`); unused by the current runner |
| `temperature` | float | Loaded (default `0.0`); unused by the current runner |
| `max_tokens` | int | Loaded (default `256`); unused by the current runner |
| `reasoning` | string | Loaded (default `none`); unused by the current runner |
