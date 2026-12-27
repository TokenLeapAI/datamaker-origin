# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`tables` and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `tables` | path | Prevalence, visit, lexicon, and label tables (`tables.json`) |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Note / annotation temperature (default / smoke YAML `0.7`) |
| `max_tokens` | int | Max generation tokens (default / smoke YAML `1024`) |
| `reasoning` | string | Loaded from YAML; chat calls currently send OpenRouter `reasoning.effort: none` |
| `n_patients` | int | Synthetic patients (default / smoke YAML `2`; paper `100`) |
| `visits_per_patient` | int | Visits scheduled per patient (default / smoke YAML `2`). Value `2` uses the first and last `tables.years` |
| `density` | float | Keyword-count multiplier (default / smoke YAML `2`; paper `5`) |
| `keyword_cap` | int | Max keywords per visit (default / smoke YAML `4`) |
| `seed` | int | RNG seed for personas, visits, and keywords (default / smoke YAML `7`) |
