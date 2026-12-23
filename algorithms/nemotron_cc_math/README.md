# nemotron_cc_math

**Paper:** Nemotron-CC-Math: A 133 Billion-Token-Scale High Quality Math Pretraining Dataset  
**Authors:** Rabeeh Karimi Mahabadi, Sanjeev Satheesh, Shrimai Prabhumoye, Mostofa Patwary, Mohammad Shoeybi, Bryan Catanzaro (NVIDIA / Boston University)  
**arXiv:** [https://arxiv.org/abs/2508.15096](https://arxiv.org/abs/2508.15096)  
**GitHub:** [https://github.com/NVIDIA-NeMo/Curator](https://github.com/NVIDIA-NeMo/Curator) (math tutorials; this package is a fixture-scale stand-in of the paper recipe)

## Pipeline description

This project implements a smoke-scale stand-in of the paper’s **math pretraining curation** path. Given lynx-text-style math pages and tiny benchmark refs, it LLM-cleans pages, scores FineMath-like quality, MinHash near-dedups, decontaminates, and writes a curated math corpus.

Stages:

1. **Load inputs** — page JSONL (`id`, `text`, optional `url`) and benchmark JSONL (`text` or `question`).
2. **Clean** — LLM removes boilerplate and returns `cleaned_text` (+ `notes`). Survivors are written to `cleaned.jsonl`.
3. **Quality** — LLM scores FineMath-style quality 1–5. Drop rows with `score < min_quality`.
4. **MinHash near-dedup** — 5-token shingles, 32-perm signatures; drop if Jaccard vs an already kept signature is ≥ `minhash_threshold`.
5. **Decontam** — drop if TF-IDF cosine vs any benchmark string is ≥ `decontam_threshold`.
6. **Emit** — kept rows to `corpus.jsonl`; rejects to `rejected.jsonl`.

It does **not** run Common Crawl WARC / lynx at scale, local Phi-4, or pretraining.

## Example walkthrough (one math page)

Below is one real path from `quick.yaml` for page `page_frac`. LLM cleaned text and quality scores can vary across runs.

### 1. Load inputs

```json
{
  "id": "page_frac",
  "url": "https://example.edu/fractions",
  "text": "Home | Login | Ads\nFractions\nA fraction a/b represents a parts of b. Example: 1/2 + 1/3 = 5/6.\nAlso write $\\frac{1}{2}+\\frac{1}{3}=\\frac{5}{6}$.\nSubscribe for more!"
}
```

```json
{
  "id": "gsm_sample",
  "text": "Janet has 3 apples and buys 2 more. How many apples does she have?"
}
```

The fixture also includes `page_quad`, near-duplicate `page_frac_dup`, spam `page_spam`, and `page_linear`, plus a second benchmark `math_sample`.

### 2. Clean → `cleaned.jsonl`

```json
{
  "id": "page_frac",
  "url": "https://example.edu/fractions",
  "cleaned_text": "Fractions\n\nA fraction a/b represents a parts of b. Example: $\\frac{1}{2} + \\frac{1}{3} = \\frac{5}{6}$.",
  "notes": "Removed navigation links (Home, Login, Ads) and subscription call-to-action. Standardized the inline math example to LaTeX format ($...$). Removed redundant plain-text representation of the equation."
}
```

On this smoke run `page_spam` failed to parse `cleaned_text` after two attempts and was written to `rejected.jsonl` as `{"stage": "clean", "id": "page_spam", "error": "cleaned_text"}`.

### 3–6. Quality, MinHash, decontam → `corpus.jsonl` / `rejected.jsonl`

`page_frac` scored `3` (`min_quality: 2`) and was kept:

```json
{
  "id": "page_frac",
  "url": "https://example.edu/fractions",
  "text": "Fractions\n\nA fraction a/b represents a parts of b. Example: $\\frac{1}{2} + \\frac{1}{3} = \\frac{5}{6}$.",
  "quality_score": 3
}
```

(`model` / `generated_at` are always written on corpus rows.) Near-duplicate `page_frac_dup` was rejected as `{"stage": "dedup", "id": "page_frac_dup"}`. This run kept `page_frac`, `page_quad`, and `page_linear`.

## Prerequisites

- Python 3.10+
- An OpenAI-compatible API key ([OpenRouter](https://openrouter.ai/) by default; also OpenAI, vLLM, etc.)

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here
# Default base URL is OpenRouter; override for other OpenAI-compatible endpoints
# export OPENAI_BASE_URL=https://api.openai.com/v1
```

## Run

From `nemotron_cc_math/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (5 lynx-like pages, 2 benchmark refs)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Clean / quality parse failures are logged and the doc is skipped. Exit code 1 if no documents are kept.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (5 mock pages, flash chat cleaner / scorer, fixture-friendly `min_quality: 2`). The paper builds a 133B-token math corpus from Common Crawl with Phi-4 cleaning and FineMath-style quality. To approximate that **curation** path (not pretraining), do the following.

### 1. Prepare lynx-rendered math pages

Replace `documents.jsonl` with extracted page text (`id`, `text`, optional `url`). Replace `benchmarks.jsonl` with MATH / GSM-style strings (`text` or `question`). Full CC dumps are not shipped here.

### 2. Raise quality / scale knobs

Create a new YAML (copy `quick.yaml`) and point paths at full inputs. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| input | CC → lynx text | 5 fixture lynx-like pages |
| cleaner / quality | Phi-4 / FineMath clf | OpenRouter LLM |
| `min_quality` | 3+ / 4+ variants | `2` (fixture-friendly) |
| MinHash | large-scale | `minhash_threshold: 0.8`, 32 perms |
| decontam | vs MATH/GSM… | TF-IDF cosine, `decontam_threshold: 0.9`, 2 refs |
| `workers` | multi-process at scale | `1` (accepted; run is serial) |

Raise the corpus size and point `model` at a strong OpenAI-compatible endpoint. `reasoning` is validated but unused by this package’s chat calls.

### 3. Prefer a strong text endpoint

Point `OPENAI_BASE_URL` / `model` at OpenRouter or a local vLLM OpenAI-compatible server.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Common Crawl WARC ingest and lynx rendering at scale
- Local Phi-4 cleaning and the FineMath classifier checkpoint
- 133B-token corpus construction and math pretraining

Also known stand-ins vs the paper: LLM cleaner / scorer; TF-IDF cosine decontam instead of n-gram overlap; tiny MinHash.
