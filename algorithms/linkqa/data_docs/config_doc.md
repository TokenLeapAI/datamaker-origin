# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`seeds`, `eval_bench`, and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `seeds` | path | Seed QA JSONL |
| `eval_bench` | path | Decontamination JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Synthesis temperature (default `0.2`). Annotation and merge use `0.0`; refine uses `0.1`. |
| `max_tokens` | int | Max generation tokens (default `2048`; smoke YAML `8192`) |
| `reasoning` | string | Loaded from YAML; chat calls currently send OpenRouter `reasoning.effort: none` |
| `walk_length` | int | KP path length (paper optimal `3`; smoke YAML `2`) |
| `num_paths` | int | Total hybrid walks to sample (smoke YAML `2`) |
| `mix_lambda` | float | Coverage fraction of `num_paths` (paper / default `0.5`) |
| `gen_num` | int | New questions requested per seed group (smoke YAML `2`) |
| `question_format` | string | `essay_question` or `multiple_choice` (default `essay_question`) |
| `education_level` | string | Role filled into the synthesis prompt (default `college`) |
| `kp_cosine` | float | Co-occurrence-vector cosine used to merge KPs (default `0.9`) |
| `decontam_cosine` | float | Token-cosine threshold vs eval items (default `0.9`) |
| `random_seed` | int | RNG seed for walks and label sampling (default `7`) |
| `difficulty_dist` | map | Target difficulty sampling weights (paper `H1` 10%, `H2` 15%, `H3`–`H5` 25% each) |
| `discipline_dist` | map | Target discipline sampling weights (smoke YAML `{Mathematics: 1.0}`) |
