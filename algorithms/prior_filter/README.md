# Prior-based Noisy Text Filtering (`prior_filter`)

Minimal quick-run of [Prior-based Noisy Text Data Filtering: Fast and Strong Alternative For Perplexity](https://arxiv.org/abs/2509.18577)
(Seo et al., ICLR 2026), based on [ybseo-ac/prior_filter](https://github.com/ybseo-ac/prior_filter).

Pipeline (LLM-free):

1. Estimate corpus token priors \(p_{\mathrm{prior}}\)
2. Score each doc with prior-mean \(\mu_d\) and prior-std \(\sigma_d\)
3. Keep the median-band intersection on \(\mu/\sigma\) ranks (~`retain_ratio`)

It does **not** train GPT-2 reference models, compute PPL, or download Dolma.


## Supported tasks

- Fast statistical pretraining-data filtering without a reference LM

## Prerequisites

- Python 3.10+
- PyYAML (`pip install -r requirements.txt`)
- No LLM key required for the default quick run

## Run

```bash
python3 run.py --config io_data/config/quick.yaml
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

`--print-llm-io` is accepted for CLI parity (no-op; pipeline is LLM-free).

## Configuration

| Key | Paper / source | Quick |
|-----|----------------|-------|
| tokenizer | GPT-2-large | `whitespace` |
| prior | TF (paper) / TF×DF upstream file | `prior_mode: tf` |
| blocks | 512–2048 tokens | whole fixture docs |
| retain | ~50% median band | `retain_ratio: 0.5` |
| subsample \(b\) | can be 1% | `subsample_ratio: 1.0` |

## Input / output

**Input:** `documents.jsonl` (`id`, `text`).

**Output:** `run-<timestamp>/` with `doc_scores.jsonl`, `kept.jsonl`, `filtered.jsonl`, `token_priors.json`, `run_summary.json`, `run.log`.

## Error handling

- Docs below `min_tokens` are filtered.
- Exit code 1 if nothing is kept.
