# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded.jsonl` | Stage 1 snapshot of input pages |
| `length_dropped.jsonl` | Pages with word count `≥ max_words` |
| `rephrased.jsonl` | Length-kept pages plus Wikipedia-style rewrites |
| `margin.jsonl` | Token-delta ratios and `within_margin` flags |
| `stripped.jsonl` | Wiki text after formatting strip |
| `scores.jsonl` | Raw / wiki / no-formatting educational scores |
| `final.jsonl` | Per-page audit with threshold keep / reversal flags |
| `run_summary.json` | Counts, reversal count, artifact index |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

If `final.jsonl` is empty, the run exits with code 1. Surviving pages are always written to `final.jsonl`; the file is an audit, not a filtered pretraining corpus.

## `rephrased.jsonl` / `margin.jsonl` / `stripped.jsonl`

Source fields plus `word_count`, `domain`, `wiki_text`, `rephrase_raw`. Margin rows add `token_delta_ratio` and `within_margin`. Stripped rows add `wiki_text_no_formatting`.

## `scores.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `raw_score` / `wiki_score` / `wiki_no_fmt_score` | int / null | Parsed 0–5 educational scores |
| `raw_score_int` / `wiki_score_int` | int / null | Scores clipped and rounded |
| `score_*_response` | string | Scorer responses |

## `final.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` / `url` / `domain` | mixed | Page identity and keyword domain |
| `text` / `wiki_text` / `wiki_text_no_formatting` | string | Raw and rewritten text |
| `raw_score` / `wiki_score` / `wiki_no_fmt_score` | int / null | Educational scores |
| `token_delta_ratio` / `within_margin` | float / bool | Whitespace word-count delta vs the source page. Out-of-margin rows stay in the audit |
| `keep_raw_t3` / `keep_wiki_t3` / `keep_raw_t4` / `keep_wiki_t4` | bool | Threshold keep flags |
| `reversal_t3` / `reversal_t4` | bool | Raw below threshold, wiki at or above |
| `model` | string | Model id |
| `generated_at` | string | UTC timestamp |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `loaded` / `length_kept` / `length_dropped` / `rephrased` / `final` | int | Stage counts |
| `reversals_t3` | int | Pages that reverse the threshold-3 decision |
| `model` | string | Model id |
| `artifacts` | string[] | Artifact filenames listed by the runner |
