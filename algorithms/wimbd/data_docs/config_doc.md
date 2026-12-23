# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`documents`, `benchmarks`, and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `documents` | path | Corpus JSONL (`id`, `text`) |
| `benchmarks` | path | Benchmark JSONL (`id`, `inputs`) |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `ngram_n` | int | Word n-gram size for frequency counts (default `2`) |
