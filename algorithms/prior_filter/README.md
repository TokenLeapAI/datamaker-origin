# prior_filter

**Paper:** Prior-based Noisy Text Data Filtering: Fast and Strong Alternative For Perplexity  
**Authors:** Yeongbin Seo, Gayoung Kim, Jaehyung Kim, Jinyoung Yeo (Yonsei University)  
**arXiv:** [https://arxiv.org/abs/2509.18577](https://arxiv.org/abs/2509.18577)  
**GitHub:** [https://github.com/ybseo-ac/prior_filter](https://github.com/ybseo-ac/prior_filter)

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s **prior-based** noisy-text filter. Given documents, it estimates corpus token priors, scores each document with prior-mean `μ_d` and prior-std `σ_d`, then keeps the median-band intersection on `μ` / `σ` ranks at about `retain_ratio`.

Stages:

1. **Load documents** — JSONL with `id`, `text`.
2. **Optional prior subsample** — if `0 < subsample_ratio < 1`, draw that fraction of docs (`random.Random(0)`) for prior estimation only.
3. **Tokenize + priors** — `whitespace` or `word` tokenizer; `prior_mode` `tf` or `tfdf`. Write `token_priors.json` (mode, vocab size, top 50 tokens).
4. **Score** — `μ_d` is the mean of `log p_prior`; `σ_d` is the sample std of `p_prior * 1000`. Docs with fewer than `min_tokens` are marked `too_short`. Write `doc_scores.jsonl`.
5. **Median-band keep** — among eligible docs, search a rank half-width so the intersection of middle `μ` and `σ` bands is just above `retain_ratio`. Write `kept.jsonl` / `filtered.jsonl`.

It does **not** tokenize with GPT-2, split Dolma into 512-token blocks, train GPT-2 137M / 1.5B models, or compute reference-model perplexity.

## Example walkthrough (one kept doc, one filtered doc)

Real `quick.yaml` smoke run (`run-20261223-054118`). No LLM.

### 1. Load inputs

```json
{
  "id": "clean_essay",
  "text": "The history of mathematics shows that careful reasoning and clear definitions help students learn. Teachers often use examples, practice problems, and step-by-step explanations so that learners can build intuition about fractions, algebra, and geometry over time."
}
```

```json
{
  "id": "noisy_repeat",
  "text": "the the the the the the the the the the the the the the the the the the the the the the the the"
}
```

The fixture has eight short rows. All eight met `min_tokens: 5`.

### 2–4. Priors + scores

`clean_essay` scores (from `doc_scores.jsonl`):

```json
{
  "doc_id": "clean_essay",
  "n_tokens": 36,
  "mu": -5.006840569341607,
  "sigma": 7.676067649392425,
  "too_short": false
}
```

Corpus medians on this run: `median_mu ≈ -4.9143`, `median_sigma ≈ 5.4290`.

### 5. Median band → `kept.jsonl`

```json
{
  "id": "clean_essay",
  "text": "The history of mathematics shows that careful reasoning and clear definitions help students learn. ...",
  "mu": -5.006840569341607,
  "sigma": 7.676067649392425,
  "n_tokens": 36,
  "delta_mu": 0.09250333711407421,
  "delta_sigma": 2.2471041182743106,
  "decision": "keep"
}
```

`noisy_repeat` is filtered (`mu ≈ -1.978`, `sigma ≈ 0`). On this fixture the run kept `clean_essay`, `clean_news`, `noisy_spam`, `code_snippet` and filtered `clean_science`, `noisy_gibberish`, `noisy_list`, `noisy_repeat` (`run_summary.json`: `"docs": 8`, `"kept": 4`). With only eight short documents, the rank band is a weak stand-in for the paper’s 512-token Dolma blocks.

## Prerequisites

- Python 3.10+
- No API key (LLM-free)

```bash
pip install -r requirements.txt
```

## Run

From `prior_filter/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (8 fixture docs → TF priors → median-band keep ~50%)
python3 run.py --config io_data/config/quick.yaml

# Flag is accepted; this LLM-free pipeline treats it as a no-op
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — accepted by `run.py`; unused because the pipeline makes no LLM calls

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (8 mock docs, whitespace tokens, whole-document scores, `retain_ratio: 0.5`). The paper tokenizes Dolma with GPT-2, splits 512-token blocks, estimates TF priors (optionally on a small subset), and retains about 50% via the `μ` / `σ` median-band intersection. To approximate that **filtering** path (not GPT-2 pretraining), do the following.

### 1. Prepare a full candidate dump

Replace `documents.jsonl` with pretraining blocks (schema: `id`, `text`). Dolma / Pile-GitHub dumps are not shipped here. Prefer fixed-length token blocks if you can pre-split them; this runner scores each JSONL row as one document.

### 2. Align tokenizer, prior, and retain knobs

Create a new YAML (copy `quick.yaml`) and point `documents` at the full JSONL.

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| tokenizer | GPT-2 | `whitespace` |
| prior | TF (paper); upstream scoring file also uses TF×DF | `prior_mode: tf` |
| block size | 512 tokens (also studies 1024 / 2048) | whole fixture docs |
| retain | ~50% median band | `retain_ratio: 0.5` |
| prior subsample | small `b` still tracks full-corpus outliers | `subsample_ratio: 1.0` |

Switch `prior_mode` to `tfdf` if you want the upstream TF×DF prior. Lower `subsample_ratio` on a large dump if you only need approximate priors.

### 3. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- GPT-2 tokenizer and 512-token blocking of Dolma
- PPL baseline filtering and 20-benchmark evals
- GPT-2 137M / 1.5B pretraining
- Multilingual outlier studies and Pile-GitHub code experiments

Also known stand-ins vs the paper: whitespace tokens; whole fixture documents instead of 512-token blocks; eight-row rank bands instead of 600K-sample percentile cuts.
