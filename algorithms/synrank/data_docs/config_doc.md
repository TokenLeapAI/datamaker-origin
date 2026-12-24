# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`english`, `noisy`, and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `english` | path | Knowledge-rich English JSONL |
| `noisy` | path | Noisy target-language JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `model` | string | Translator model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Translation temperature (default `0.0`) |
| `max_tokens` | int | Max translation tokens (default `1024`) |
| `reasoning` | string | If truthy, sent as OpenRouter `reasoning.effort` (smoke YAML `none`) |
| `target_lang` | string | Language name filled into the translation prompt (default `Swahili`) |
| `max_tokens_doc` | int | Whitespace-token truncation before ranking (default `512`) |
| `keep_fraction` | float | Fraction of noisy docs kept after round-1 ranking (default `0.5`; at least 1 doc) |
| `promote_k` | int | Top round-0 noisy docs added as real positives (default `1`) |
| `ngram_max` | int | Max word n-gram order for the hashed ranker (paper FastText uses `3`; default `3`) |
