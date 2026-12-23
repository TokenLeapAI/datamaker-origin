# openwebmath

**Paper:** OpenWebMath: An Open Dataset of High-Quality Mathematical Web Text  
**Authors:** Keiran Paster, Marco Dos Santos, Zhangir Azerbayev, Jimmy Ba  
**arXiv:** [https://arxiv.org/abs/2310.06786](https://arxiv.org/abs/2310.06786)  
**GitHub:** [https://github.com/keirp/OpenWebMath](https://github.com/keirp/OpenWebMath)

## Pipeline description

This project implements a **heuristic stand-in** for the OpenWebMath math-web curation path. Given already-extracted web documents (`id`, `domain`, `text`), it prefilters non-math pages, scores mathematical vocabulary, applies a unigram perplexity heuristic and a domain blacklist, then drops near-duplicates and writes kept / filtered JSONL for math pretraining text.

Stages (from `run.py`):

1. **Load** — read `documents.jsonl` and snapshot it to `loaded.jsonl`. Build a tiny unigram reference from a proof-style seed string.
2. **Prefilter** — drop pages with no LaTeX markers, a tiny math-token score, and no `"math"` substring (`prefilter_no_math`).
3. **Math score** — drop pages whose math-token fraction is below `math_threshold_latex` or `math_threshold_plain`.
4. **Perplexity heuristic** — drop pages whose add-one unigram perplexity vs the seed exceeds `ppl_threshold`.
5. **Domain blacklist** — drop `profiles.example.com` and `search.example.com`.
6. **Near-dup** — among survivors, drop later pages whose 5-character shingle Jaccard vs an earlier keep is ≥ `dedup_jaccard`.

It does **not** extract HTML/LaTeX from Common Crawl, run FastText language ID, train MathScore or KenLM, SimHash-dedup at paper scale, or train 1.4B models.

## Example walkthrough (one math page)

Below is the real `quick.yaml` path for fixture `m1`, including the scores written by the filter stages.

### 1. Load inputs

```json
{
  "id": "m1",
  "domain": "math.stackexchange.example",
  "text": "Theorem: For any matrix A, the integral of det(A) relates to eigenvalues. Proof uses algebra. $$ \\sum_i \\lambda_i $$"
}
```

### 2–5. Filter pipeline → `filter_decisions.jsonl`

LaTeX markers (`$$`) set `has_latex: true`, so the keep threshold is `math_threshold_latex: 0.05`. Math score `0.35` and unigram ppl `15.14` both pass; the domain is not blacklisted:

```json
{
  "id": "m1",
  "domain": "math.stackexchange.example",
  "text": "Theorem: For any matrix A, the integral of det(A) relates to eigenvalues. Proof uses algebra. $$ \\sum_i \\lambda_i $$",
  "has_latex": true,
  "math_score": 0.35,
  "ppl": 15.136135474566853,
  "decision": "keep",
  "reason": ""
}
```

On the same run, `m2` dropped as `prefilter_no_math` and `m3` dropped as `math_score<0.15`.

### 6. Near-dup → `kept.jsonl`

`m1` is the first survivor, so it is kept. `m4` is also kept. `m5` is a near-duplicate of `m4` and is written to `filtered.jsonl` with `reason: "near_dup"`. Final kept count: 2.

```json
{
  "id": "m1",
  "domain": "math.stackexchange.example",
  "text": "Theorem: For any matrix A, the integral of det(A) relates to eigenvalues. Proof uses algebra. $$ \\sum_i \\lambda_i $$",
  "has_latex": true,
  "math_score": 0.35,
  "ppl": 15.136135474566853,
  "decision": "keep",
  "reason": ""
}
```

## Prerequisites

- Python 3.10+
- No LLM API key (pipeline is heuristic-only)

```bash
pip install -r requirements.txt
```

## Run

From `openwebmath/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (5 fixture pages → math filters + near-dup)
python3 run.py --config io_data/config/quick.yaml

# Flag is accepted; this LLM-free pipeline treats it as a no-op
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — accepted by `run.py`; unused because the pipeline makes no LLM calls

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (5 mock pages, loosened math/ppl thresholds). The paper builds 14.7B tokens from Common Crawl HTML. To approximate that **data-curation** pipeline (not model training), do the following.

### 1. Prepare extracted web text

Replace `documents.jsonl` with English pages that already have extracted text (`id`, `domain`, `text`). Full HTML extraction, boilerplate removal, and LaTeX recovery are out of scope here.

### 2. Raise filter knobs toward paper values

Create a new YAML (copy `quick.yaml`). Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| documents | Common Crawl HTML extracts | 5 mock pages |
| math keep threshold with LaTeX | MathScore > 0.17 | `math_threshold_latex: 0.05` |
| math keep threshold without LaTeX | MathScore > 0.8 | `math_threshold_plain: 0.15` |
| perplexity | KenLM on Proof-Pile, drop ppl > 15,000 | unigram seed heuristic, `ppl_threshold: 50.0` |
| dedup | SimHash, threshold 0.7 | 5-char shingle Jaccard, `dedup_jaccard: 0.7` |
| domain filter | manual popular-domain inspection | two hard-coded example domains |

Code defaults in `lib/config.py` already match the paper MathScore cuts (`0.17` / `0.8`) and `ppl_threshold: 15.0`; the smoke YAML is intentionally looser.

### 3. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Common Crawl WARC download, HTML prefilter, and LaTeX-preserving text extraction
- FastText English language ID
- Trained MathScore classifier and KenLM Proof-Pile perplexity
- SimHash / text-dedup at crawl scale
- Manual inspection of the most popular domains
- 1.4B-parameter training and MATH / GSM8k evals

Also known stand-ins vs the paper: math-token fraction instead of MathScore; seed unigram perplexity instead of KenLM; character-shingle Jaccard instead of SimHash.
