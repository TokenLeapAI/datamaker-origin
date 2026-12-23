# Output data

Each run creates a new directory under `output_dir` (default `io_data/output_data/`):

```
io_data/output_data/run-YYYYMMDD-HHMMSS/
├── synthetic.jsonl
├── mixture.jsonl
└── run.log
```

## `synthetic.jsonl`

Filtered WRAP rephrases. Written incrementally (append + flush). Each invocation writes a fresh `run-<timestamp>/` directory; inside a run dir, resume skips existing `(source_id, style)`.

**Minimum schema**

| Field | Description |
|-------|-------------|
| `id` | `{source_id}__{style}` |
| `style` | `easy` / `medium` / `hard` / `qa` |
| `text` | Filtered synthetic paraphrase |
| `source_id` | Original web doc id |

**Extra** (`--include-extra-fields`): `model`, `generated_at`, `source_text` (truncated source).

## `mixture.jsonl`

Rewritten each successful mix stage. Approximates paper 1:1 real:synthetic by document count.

**Minimum schema**

| Field | Description |
|-------|-------------|
| `id` | Mixture row id |
| `text` | Document text |
| `source_type` | `real` or `synthetic` |

**Extra** (`--include-extra-fields`): `style` (synthetic rows), `source_id`.

## `run.log`

Stage progress, counts, and (if `--print-llm-io`) full LLM prompts/responses.

## PPL eval runs (`run-ppl-YYYYMMDD-HHMMSS/`)

Created by `eval_perplexity.py`:

```
io_data/output_data/run-ppl-YYYYMMDD-HHMMSS/
├── perplexity.json
└── run_ppl.log
```

### `perplexity.json`

Overall, per-domain, and per-doc teacher-forced perplexity for the configured local causal LM.

| Field | Description |
|-------|-------------|
| `model_name` | HF model id (default `EleutherAI/pythia-160m`) |
| `max_length` / `stride` | Sliding-window settings |
| `device` | Resolved device (`cpu` / `cuda` / `mps`) |
| `n_docs` / `n_tokens` / `nll_sum` / `perplexity` | Aggregate stats |
| `per_domain` | List of `{domain, n_docs, n_tokens, nll_sum, perplexity}` |
| `per_doc` | List of `{id, domain, n_tokens, nll_sum, perplexity}` |

### `run_ppl.log`

Load counts, overall + per-domain PPL, output paths.

## Appendix C analysis runs (`run-analysis-YYYYMMDD-HHMMSS/`)

Created by `eval_analysis.py` (diagnostics only — not used as training filters):

```
io_data/output_data/run-analysis-YYYYMMDD-HHMMSS/
├── analysis.json
└── run_analysis.log
```

### `analysis.json`

| Field | Description |
|-------|-------------|
| `embedding_model` | HF encoder id (default SimCSE BERT) |
| `device` | Resolved device |
| `remove_outliers` / `outlier_z` | Paper-style ±zσ filtering |
| `n_real` / `n_synthetic` / `n_pairs` | Counts |
| `mean_cosine_real_synthetic` | Mean real↔synthetic cosine |
| `mean_cosine_real_real` | Mean distinct real↔real cosine baseline |
| `pairs` | Per-pair `{source_id, style, synthetic_id, cosine}` |
| `per_doc` | Per-doc Flesch–Kincaid + TTR |
| `per_group` | Per-style / real aggregates |

### `run_analysis.log`

Load counts, mean cosines, per-group FK / TTR, output paths.
