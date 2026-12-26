# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `loaded_seeds.jsonl` | Stage 1 snapshot of seed concept sets |
| `loaded_fewshot.jsonl` | Stage 1 snapshot of few-shot exemplars |
| `expanded_raw.jsonl` | Raw expansion responses and parsed keywords |
| `concept_sets.jsonl` | Expanded (or fallback) concept sets |
| `candidates_dyn.jsonl` | Dynamic few-shot candidates |
| `candidates_ms.jsonl` | Multi-sentence few-shot candidates |
| `candidates_cot.jsonl` | CoT candidates |
| `candidates_all.jsonl` | Union of the three strategies |
| `coverage_kept.jsonl` / `coverage_dropped.jsonl` | Keyword-coverage and length filter |
| `quality_scores.jsonl` | Coverage survivors plus integer quality scores |
| `quality_kept.jsonl` | Rows with `quality ≥ quality_threshold` |
| `local_selected.jsonl` | Top `local_k` locally diverse rows per concept set |
| `global_scores.jsonl` | Local survivors ranked by quality + global diversity |
| `final.jsonl` | Top `final_k` prompt / completion pairs |
| `run_summary.json` | Counts, hyperparameters, artifact index |
| `run.log` | Stage logs (and full LLM I/O if `--print-llm-io`) |

If `final.jsonl` is empty, the run exits with code 1.

## `concept_sets.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | `{seed_id}-exp` |
| `seed_id` | string | Parent seed id |
| `anchors` | string[] | Two sampled seed keywords |
| `added` | string[] | Parsed expansion keywords |
| `concepts` | string[] | Anchors plus added keywords |
| `raw` | string | Expansion LLM response |

## Candidate rows

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | `{concept_id}-{strategy}-{i}` |
| `concept_id` | string | Parent concept-set id |
| `concepts` | string[] | Target keywords |
| `strategy` | string | `dyn`, `ms`, or `cot` |
| `sentence` | string | Generated sentence |
| `raw` | string | Present on CoT rows |

## `quality_kept.jsonl` / `local_selected.jsonl`

Candidate fields plus `quality`. Local rows also include `d_local`.

## `final.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Winning candidate id |
| `prompt` | string | Comma-joined concept set |
| `completion` | string | Selected sentence |
| `quality` | int | LLM quality score |
| `diversity` | float | Global diversity score |
| `score` | float | Min-max quality + diversity |
| `strategy` | string | Winning generation strategy |
| `concept_set` | string[] | Target keywords |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `counts` | object | `seeds`, `concept_sets`, `candidates`, `coverage_kept`, `quality_kept`, `local_selected`, `final` |
| `hyperparameters` | object | `model`, `n_candidates`, `quality_threshold`, `local_k`, `final_k` |
| `artifacts` | string[] | Artifact filenames listed by the runner |
