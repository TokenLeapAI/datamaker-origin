# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded.jsonl` | Stage 1 snapshot of input documents |
| `filter_decisions.jsonl` | Stages 2–5 decision row for every input page |
| `kept.jsonl` | Pages that survived filters and near-dup |
| `filtered.jsonl` | Near-dup drops only (`reason: near_dup`); earlier filter drops stay in `filter_decisions.jsonl` |
| `run_summary.json` | End-of-run counts and artifact names |
| `run.log` | Stage logs |

## `filter_decisions.jsonl` / `kept.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Document id |
| `domain` | string | Input domain |
| `text` | string | Input text |
| `has_latex` | bool | True if any math marker (`mathjax`, `<math`, `\\frac`, `\\sum`, `\\int`, `$$`, `$`) appears |
| `math_score` | float | Fraction of tokens that look mathematical |
| `ppl` | float | Unigram perplexity vs the proof seed |
| `decision` | string | `keep` or `drop` |
| `reason` | string | Empty on keep; otherwise `prefilter_no_math`, `math_score<…`, `ppl>…`, or `domain_blacklist` |

## `filtered.jsonl`

Same fields as a kept row, with `decision` set to `drop` and `reason` set to `near_dup`.

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `docs` | int | Input document count |
| `kept` | int | Final kept count |
| `artifacts` | list | Written JSONL names plus `run.log` |
