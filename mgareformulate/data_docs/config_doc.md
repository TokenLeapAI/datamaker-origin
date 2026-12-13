# Config keys

All keys are required. Paths are resolved relative to the config file directory unless absolute. Output names must be file names, not paths; each run writes them under `output_dir/run-<timestamp>/`.

| Key | Type | Purpose |
|-----|------|---------|
| `documents` | path | Seed JSONL (`id`, `text`, optional `source`) |
| `output_dir` | path | Parent of per-run directories |
| `corpus_output` | filename | Kept reformulations (`mga_corpus.jsonl`) |
| `rejected_output` | filename | Dropped pairs (`rejected.jsonl`) |
| `pairs_output` | filename | Parsed genre-audience pairs |
| `run_log` | filename | Stage log |
| `prompt_genre_audience` | str | Must be `genre_audience` |
| `prompt_reformulate` | str | `reformulate_base`, `reformulate_strict`, or `reformulate_relaxed` |
| `prompt_judge` | str | Must be `limited_consistency` |
| `pairs_per_document` | int (≥1) | Pairs requested per document (paper: 5) |
| `min_consistency_score` | int 1–5 | Keep scores greater than or equal to this value (paper: 3) |
| `min_keyword_coverage` | float [0, 1] | Drop cleaned text below this source-token overlap |
| `min_cleaned_chars` | int (≥1) | Drop text shorter than this after boilerplate removal |
| `max_source_chars` | int (≥1) | Truncate source text to this many characters before prompting |
| `high_freq_min_docs` | int (≥2) | A repeated line must appear in at least this many kept documents |
| `high_freq_min_fraction` | float (0, 1] | And in at least this fraction of kept documents |
| `high_freq_min_chars` | int (≥1) | Ignore shorter normalized lines when counting frequency |
| `model` | str | Provider model id (OpenAI / OpenRouter / etc.) |
| `genre_temperature` | float | Temperature for Prompt 3 |
| `reformulate_temperature` | float | Temperature for the rewrite |
| `judge_temperature` | float | Temperature for Prompt 4 |
| `genre_max_tokens` | int (≥1) | Max tokens for pair generation |
| `reformulate_max_tokens` | int (≥1) | Max tokens for the rewrite |
| `judge_max_tokens` | int (≥1) | Max tokens for the judger |
| `reasoning` | null / bool / str / int / map | Reasoning control; OpenRouter object or OpenAI `reasoning_effort` (`none` for the quick run) |
| `workers` | int (≥1) | Thread pool size over documents |

Boilerplate matching uses a fixed 160-character short-line cutoff in `lib/clean.py`. That cutoff is not a YAML key. The paper lists example phrases and does not give a character limit.
