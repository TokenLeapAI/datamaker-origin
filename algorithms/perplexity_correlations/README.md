# perplexity_correlations

**Paper:** Improving Pretraining Data Using Perplexity Correlations  
**Authors:** Tristan Thrush, Christopher Potts, Tatsunori Hashimoto  
**arXiv:** [https://arxiv.org/abs/2409.05816](https://arxiv.org/abs/2409.05816)  
**GitHub:** [https://github.com/TristanThrush/perplexity-correlations](https://github.com/TristanThrush/perplexity-correlations)

## Pipeline description

This project implements the paper’s **training-free domain selection** path. Given pages labeled by domain, a public-model bits-per-byte matrix, and a benchmark-error vector, it computes per-domain rank correlations, projects those scores onto a token-capped simplex, and keeps pages from positive-weight domains until a token budget is filled.

Stages:

1. **Load** — pages (`id`, `domain`, `text`, `n_tokens`), `model_matrix.json` (`domains`, `models`, `bpb`), and `benchmarks.json` (`models`, `error`).
2. **Rank correlations γ** — Spearman correlation between each domain’s per-model BPB column and the benchmark-error vector.
3. **Project to a capped simplex** — zero negative γ, normalize, and clip by `available_tokens[domain] / token_budget`.
4. **Select pages** — domains with weight > 0 are eligible; walk pages in file order and keep a page if its domain is eligible and `used + n_tokens ≤ token_budget`.

It does **not** score 90 Open LLM Leaderboard models, train 160M / 1.4B LMs, or fit the paper’s page-level fastText classifier.

## Example walkthrough (one wiki page)

Below is the real `quick.yaml` path for fixture page `p1`, plus the domain-level γ and weights from that run.

### 1. Load inputs

```json
{"id": "p1", "domain": "wiki", "text": "Encyclopedic article on photosynthesis with clear scientific exposition.", "n_tokens": 40}
```

`model_matrix.json` has 4 models × 5 domains. `benchmarks.json` error is `[0.2, 0.3, 0.5, 0.7]`.

### 2. Rank correlations → `gamma.json`

Wiki BPB rises with model error, so Spearman γ is `+1`. Spam and forum move the other way (`−1`):

```json
{
  "domains": ["wiki", "spam", "code", "forum", "arxiv"],
  "gamma": [0.9999999999999998, -0.9999999999999998, 0.9999999999999998, -0.9999999999999998, 0.9999999999999998]
}
```

### 3. Capped weights → `weights.json`

```json
{
  "domains": ["wiki", "spam", "code", "forum", "arxiv"],
  "weights": [0.3416666666666667, 0.0, 0.3416666666666667, 0.0, 0.31666666666666665],
  "caps": [0.5833333333333334, 0.31666666666666665, 0.5583333333333333, 0.20833333333333334, 0.31666666666666665]
}
```

### 4. Select pages → `kept.jsonl`

Eligible domains: `wiki`, `code`, `arxiv`. Budget `120` tokens. File order keeps `p1` (40) and `p2` (30), skips spam/forum, keeps `p5` (code, 35; used=105), then skips `p6` and `p8` because they would exceed the budget.

```json
{
  "id": "p1",
  "domain": "wiki",
  "text": "Encyclopedic article on photosynthesis with clear scientific exposition.",
  "n_tokens": 40,
  "decision": "keep",
  "domain_weight": 0.3416666666666667
}
```

Final keep set: `p1`, `p2`, `p5` (105 tokens).

## Prerequisites

- Python 3.10+
- No LLM API key (pipeline is LLM-free)

```bash
pip install -r requirements.txt
```

## Run

From `perplexity_correlations/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (8 fixture pages, 4 mock models → γ, weights, budgeted keep set)
python3 run.py --config io_data/config/quick.yaml

# Flag is accepted; this LLM-free pipeline treats it as a no-op
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — accepted by `run.py`; unused because the pipeline makes no LLM calls

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (8 pages, 4 mock models, `token_budget: 120`). The paper uses 90 Open LLM Leaderboard models, tens of thousands of web domains, and pretrains at 160M / 1.4B. To approximate that **data-selection** pipeline (not model training), do the following.

### 1. Prepare real BPB and benchmark tables

Replace `documents.jsonl` with domain-labeled pages (`id`, `domain`, `text`, `n_tokens`). Replace `model_matrix.json` with real per-model, per-domain BPB. Replace `benchmarks.json` with matching benchmark errors for the same model order.

### 2. Raise the token budget

Create a new YAML (copy `quick.yaml`). Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| models | 90 Open LLM Leaderboard LLMs | 4 mock ids `m1`–`m4` |
| domains | tens of thousands of web domains | 5 fixture domains |
| correlation | rank-correlation estimator γ (Spearman also analyzed) | Spearman γ |
| selection | take domains from high to low γ until the token budget | keep file-order pages whose domain weight > 0 until `token_budget` |
| `token_budget` | pretraining token target | `120` |
| page filter | optional fastText classifier on selected vs other pages | domain-level keep/filter only |

Raise `token_budget` to the training budget you actually have. Domain names in the matrix, pages, and caps must match.

### 3. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Computing BPB on public LMs
- The paper’s pairwise rank-correlation estimator (this package uses Spearman)
- Sorting domains by γ and taking all tokens of the top domains
- fastText page-level filtering
- 160M / 1.4B pretraining and benchmark evals

Also known stand-ins vs the paper: mock 4×5 BPB matrix; file-order page packing instead of domain-then-token allocation; `seed` is loaded and unused.
