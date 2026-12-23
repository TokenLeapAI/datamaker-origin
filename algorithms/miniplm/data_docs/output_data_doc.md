# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded_docs.jsonl` | Snapshot of input documents |
| `d_ref.jsonl` | Reference subset used to fit the unigram LM |
| `ref_priors.json` | Unigram vocab size and top-40 token log-priors |
| `scores.jsonl` | Per-doc teacher / ref / reward rows |
| `kept.jsonl` | Difference-sampled training slice |
| `filtered.jsonl` | Remaining docs plus `decision` |
| `run_summary.json` | Counts, knobs, and artifact index |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

## `loaded_docs.jsonl` / `d_ref.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Document id |
| `text` | string | Document text |

## `ref_priors.json`

| Field | Type | Description |
|-------|------|-------------|
| `vocab_size` | int | Number of keys in the fitted log-prior map (includes `__unk__`) |
| `top` | list | Up to 40 `[token, logp]` pairs, excluding `__unk__`, highest log-prob first |

The full prior map stays in memory; only this summary is written.

## `scores.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Document id |
| `text` | string | Document text |
| `in_d_ref` | bool | Whether the id was sampled into `D_ref` |
| `teacher_quality` | float/null | Parsed 1–100 score; `null` if the teacher call / parse failed |
| `log_p_teacher` | float/null | `log(clip(score,1,100)/100 + 1e-6)` |
| `log_p_ref` | float | Unigram mean log-prob of the document |
| `reward` | float/null | `log_p_teacher - log_p_ref` |
| `raw_teacher` | string/null | First 500 characters of the teacher reply |

## `kept.jsonl` / `filtered.jsonl`

Score fields plus:

| Field | Type | Description |
|-------|------|-------------|
| `decision` | string | `keep`, `d_ref_excluded`, `noise_filter`, or `below_topk` |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `docs` | int | Input count |
| `d_ref` | int | Reference subset size |
| `scored` | int | Scored row count |
| `kept` | int | Kept count |
| `filtered` | int | Filtered count |
| `sampling_ratio` | float | Config `sampling_ratio` |
| `ref_fraction` | float | Config `ref_fraction` |
| `model` | string | Config model id |
| `artifacts` | object | Output basenames (`loaded`, `d_ref`, `ref_priors`, `scores`, `kept`, `filtered`, `run_log`) |

The process exits `1` if `kept` is empty.
