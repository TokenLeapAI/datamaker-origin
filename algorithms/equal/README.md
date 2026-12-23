# equal

**Paper:** Not All Documents Are What You Need for Extracting Instruction Tuning Data  
**Authors:** Chi Zhang, Huaping Zhong, Hongtao Li, Chengliang Chai, Jiawei Hong, Yuhao Deng, Jiacheng Wang, Tian Tan, Yizhou Yan, Jiantao Qiu, Ye Yuan, Guoren Wang, Conghui He, Lei Cao (BIT / SenseTime / University of Arizona / Meta / Shanghai AI Lab)  
**arXiv:** [https://arxiv.org/abs/2505.12250](https://arxiv.org/abs/2505.12250)  
**GitHub:** none (anonymous code unavailable; implemented from the paper, Algorithm 1 + Appendix-style prompts)

## Pipeline description

This project implements a smoke-scale stand-in of the paper’s **EQUAL** document-selection and instruction-QA extraction recipe. Given candidate documents and a reference QA set, it warm-up extracts on a few docs, clusters documents, selects clusters with MAB DS-scores aligned to the reference set, then extracts and refines instruction pairs until a pair budget is met.

Stages:

1. **Load inputs** — candidate docs (`id`, `text`) and reference QA (`id`, `question`, `answer`). Build a TF-IDF space over docs plus concatenated reference Q/A text.
2. **Warm-up extract** — extract + refine on the first `warmup_docs` documents; blend each warmup doc vector with the average of its QA vectors; write pairs with `cluster_id: -1` and `stage: warmup`.
3. **Cluster** — k-means (`seed=0`) into `n_clusters`; initialize each cluster’s OT reward (`ot_hat`) to `0.5`.
4. **MAB loop** — pick the cluster with the highest DS score (OT estimate plus exploration bonus). Pull `docs_per_pull` remaining docs; skip docs already used in warmup. Extract + refine, keep up to 2 pairs per extract call before refine. Stop when `max_pairs` is reached, the extract-ratio document budget is exhausted, or no cluster has remaining docs. After each pull, refresh that cluster’s greedy OT similarity vs the reference vectors.
5. **Emit** — `qa_pairs.jsonl` and `rejected.jsonl`.

It does **not** train LLMs, fine-tune BGE embeddings, or run Sinkhorn OT.

## Example walkthrough (warmup doc + reference pair)

Below is one real path from `quick.yaml` for warmup doc `math_frac_01`. Extracted QA text can vary across runs.

### 1. Load inputs

```json
{
  "id": "math_frac_01",
  "text": "A fraction is a number representing part of a whole. The top number is the numerator and the bottom number is the denominator. To add fractions with the same denominator, add the numerators and keep the denominator. Example: 1/4 + 2/4 = 3/4. To multiply fractions, multiply numerators and multiply denominators: (2/3)*(3/5)=6/15=2/5 after simplifying."
}
```

```json
{
  "id": "ref_math_1",
  "question": "What is 1/4 + 2/4?",
  "answer": "3/4"
}
```

With `warmup_docs: 2`, the first warmup document is `math_frac_01` (then `math_pct_01`).

### 2. Warm-up extract → `qa_pairs.jsonl`

```json
{
  "id": "warmup_math_frac_01_0",
  "source_doc_id": "math_frac_01",
  "cluster_id": -1,
  "question": "What are the numerator and denominator in a fraction?",
  "answer": "In a fraction, the numerator is the top number representing the part of the whole, and the denominator is the bottom number representing the total number of equal parts.",
  "stage": "warmup"
}
```

The same warmup doc also produced `warmup_math_frac_01_1` (“How do you add fractions with the same denominator?”). Warm-up then processed `math_pct_01` (`warmup_docs: 2`).

### 3–4. Cluster + MAB extract → `qa_pairs.jsonl` / `rejected.jsonl`

This run clustered into sizes `[2, 2, 4]`. One MAB pull on ads-noise `noise_ads_01` returned no pairs:

```json
{
  "stage": "mab_extract",
  "reason": "empty_pairs",
  "source_doc_id": "noise_ads_01",
  "cluster_id": 1
}
```

A later pull on `math_eq_01` kept two MAB pairs, including:

```json
{
  "id": "mab_math_eq_01_4",
  "source_doc_id": "math_eq_01",
  "cluster_id": 0,
  "question": "How do you solve a linear equation of the form ax + b = c?",
  "answer": "To solve a linear equation of the form ax + b = c, isolate x by subtracting b from both sides and then dividing by a. The solution is x = (c - b) / a, provided that a is not equal to zero.",
  "stage": "mab"
}
```

(`model` / `generated_at` are written on MAB rows.) This smoke run stopped at `max_pairs: 6`.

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

From `equal/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (8 fixture docs, 4 reference QA pairs, max_pairs 6)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Per-doc extract / refine failures are logged and skipped. Exit code 1 if no QA pairs are kept.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (8 mock docs, 4 reference pairs, TF-IDF + greedy OT, flash chat model). The paper selects documents from AutoMathText / StackOverflow-scale pools with fine-tuned BGE embeddings and Sinkhorn OT. To approximate that **extraction** path (not instruction tuning), do the following.

### 1. Prepare a full candidate pool and reference set

Replace `documents.jsonl` with the candidate corpus (`id`, `text`). Replace `reference.jsonl` with the target-distribution QA set (`id`, `question`, `answer`). Full paper corpora are not shipped here.

### 2. Raise selection / extraction knobs

Create a new YAML (copy `quick.yaml`) and point paths at full inputs. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| document pool | AutoMathText / StackOverflow scale | 8 mock docs |
| reference set | curated QA | 4 fixture pairs |
| embedding | fine-tuned BGE | TF-IDF / bag stand-in |
| OT | Sinkhorn | greedy cosine OT stand-in |
| `max_pairs` | large γ budget | `6` |
| `n_clusters` | many | `3` |
| `extract_ratio` | paper document budget | `0.5` |
| model | paper LLM | `qwen/qwen3.5-flash-02-23` |
| `workers` | multi | `1` (accepted; run is serial) |

Raise `max_pairs` and point `model` at a strong OpenAI-compatible endpoint.

### 3. Prefer a strong text endpoint

Point `OPENAI_BASE_URL` / `model` at OpenRouter or a local vLLM OpenAI-compatible server.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Instruction-tuning / model training
- BGE fine-tuning and dense embedding retrieval
- Sinkhorn OT and paper-scale document pools

Also known stand-ins vs the paper: TF-IDF clustering; greedy OT; warmup embedding blend as a contrastive-learning stand-in; at most 2 pairs kept from each extract call before refine.
