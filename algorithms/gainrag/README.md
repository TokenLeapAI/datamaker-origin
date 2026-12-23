# gainrag

**Paper:** GainRAG: Preference Alignment in Retrieval-Augmented Generation through Gain Signal Synthesis  
**Authors:** Yi Jiang, Sendong Zhao, Jianbo Li, Haochun Wang, Bing Qin (Harbin Institute of Technology)  
**arXiv:** [https://arxiv.org/abs/2505.18710](https://arxiv.org/abs/2505.18710)  
**GitHub:** [https://github.com/liunian-Jay/GainRAG](https://github.com/liunian-Jay/GainRAG)

## Pipeline description

This project implements the paper’s **gain-signal synthesis / selector soft-label** recipe. Given QA items with pre-retrieved passages, it synthesizes soft gain labels for a passage selector: pseudo-passage generation, per-passage RAG answers + EM/F1, contrastive gain stand-in, EM-based filtering, and selector KD JSONL (`v = -log(PPL_CD + 1)`).

Stages:

1. **Load seed QA + retrieved passages** — items with `question`, `answers`, and Contriever-style `ctxs` (stand-in for Wikipedia top-\(k\)).
2. **Pseudo-passage (\(c_0\))** — LLM writes a short background passage from the query alone (degradation mitigation).
3. **No-retrieval baseline** — answer the question without context → EM/F1.
4. **Per-passage answers + gain** — for each retrieved passage and \(c_0\), generate with retrieval → EM/F1; compute contrastive `PPL_CD` stand-in (lower = more gain).
5. **Filter** — keep only samples whose best-gain (lowest `PPL_CD`) passage has `EM=1`.
6. **Selector format** — sort by ascending `PPL_CD`; emit `{query, pos, neg, pos_scores, neg_scores, prompt}` with \(v=-\log(\mathrm{PPL}_{CD}+1)\).

It does **not** train the BGE selector, run Contriever retrieval, or evaluate RAG.

## Example walkthrough (one QA item)

Below is one real path from `quick.yaml` for seed `hp_001`, through stages 1–6. Intermediate fields like `model` / `generated_at` / full `prompt_*` strings are omitted for brevity.

### 1. Load seed QA + retrieved passages

```json
{
  "id": "hp_001",
  "question": "Which city is the capital of France?",
  "answers": ["Paris"],
  "ctxs": [
    {
      "title": "France",
      "text": "France is a country in Western Europe. Paris is its capital and largest city, known for the Eiffel Tower and the Louvre.",
      "hasanswer": true,
      "score": "0.91"
    },
    {
      "title": "Europe geography",
      "text": "Western Europe includes France, Germany, and the Benelux countries. Many capitals lie along major rivers.",
      "hasanswer": false,
      "score": "0.72"
    },
    {
      "title": "Louvre Museum",
      "text": "The Louvre is an art museum in Paris. It houses the Mona Lisa and attracts millions of visitors each year.",
      "hasanswer": true,
      "score": "0.68"
    }
  ]
}
```

### 2. Pseudo-passage (\(c_0\))

```text
France is a country in Western Europe with a rich history dating back to the Middle Ages. Its political center has long been Paris, which was officially designated as the capital during the reign of King Philip II in the 12th century. Throughout centuries of monarchy, revolution, and empire, Paris remained the seat of government and culture. It serves as the nation's primary hub for politics, economy, and arts, housing key institutions like the Élysée Palace and the National Assembly.
```

### 3. No-retrieval baseline

```text
answer_without_retrieval: Paris
EM_without_retrieval: 1
F1_without_retrieval: 1.0
```

### 4. Per-passage answers + `PPL_CD`

With `alpha: 0.5`, every passage here yields EM=1 / F1=1.0, so the F1-contrastive stand-in gives `PPL_CD = 1.0` for all four (3 retrieved + pseudo):

| Passage | Generated answer | EM | F1 | PPL_CD |
| --- | --- | --- | --- | --- |
| France | Paris | 1 | 1.0 | 1.0 |
| Europe geography | Paris | 1 | 1.0 | 1.0 |
| Louvre Museum | Paris | 1 | 1.0 | 1.0 |
| pseudo \(c_0\) | Paris | 1 | 1.0 | 1.0 |

### 5. Filter

Best (lowest) `PPL_CD` passage has `EM=1` → keep. Written to `gain_signals.jsonl`.

### 6. Selector format → `selector_train.jsonl`

Passages sorted by ascending `PPL_CD`; soft labels \(v=-\log(\mathrm{PPL}_{CD}+1)\). First passage becomes `pos`:

```json
{
  "query": "Which city is the capital of France?",
  "pos": [
    "France\nFrance is a country in Western Europe. Paris is its capital and largest city, known for the Eiffel Tower and the Louvre."
  ],
  "neg": [
    "Europe geography\nWestern Europe includes France, Germany, and the Benelux countries. Many capitals lie along major rivers.",
    "Louvre Museum\nThe Louvre is an art museum in Paris. It houses the Mona Lisa and attracts millions of visitors each year.",
    "France is a country in Western Europe with a rich history dating back to the Middle Ages. Its political center has long been Paris, which was officially designated as the capital during the reign of King Philip II in the 12th century. Throughout centuries of monarchy, revolution, and empire, Paris remained the seat of government and culture. It serves as the nation's primary hub for politics, economy, and arts, housing key institutions like the Élysée Palace and the National Assembly."
  ],
  "pos_scores": [-0.6931471805599453],
  "neg_scores": [-0.6931471805599453, -0.6931471805599453, -0.6931471805599453],
  "prompt": "Given a query A and a passage B, determine whether the passage directly or indirectly contains an answer to the query by providing a prediction of either 'Yes' or 'No'."
}
```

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

From `gainrag/`, pick a sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (3 Hotpot-style QA items, 3 passages each)
python3 run.py --config io_data/config/quick.yaml

# Include provenance fields (model, generated_at, answers, id)
python3 run.py --config io_data/config/quick.yaml --include-extra-fields

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--include-extra-fields`** — provenance fields in selector JSONL
- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Resume: existing `query` values in the **current** run dir are skipped (fresh run dir each invocation).

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (3 short QA items, `top_k_passages: 3`, `workers: 1`). The paper synthesizes gain labels over ~**24k** retrieved QA samples (HotpotQA / WebQuestions-scale) with Contriever \(k=20\), then filters to ~**14k** selector rows. To approximate that **data-generation** pipeline (not BGE fine-tuning or RAG eval), do the following.

### 1. Prepare full QA + retrieved passages

Paper / upstream setup:

| Source | Scale (paper) | Notes |
| --- | --- | --- |
| HotpotQA (+ others) | ~20k+ questions | Multi-hop QA |
| WebQuestions | ~3.7k | Open-domain |
| Retriever | Contriever top-\(k=20\) over Wikipedia | Attach `ctxs` per question |

Convert each item to the seed JSONL schema (`question`, `answers`, `ctxs[]` with `title` / `text`). This repo only ships `qa_retrieved.jsonl` (3 fixtures) under `io_data/input_data/`; full corpora and Wikipedia indexes are not included.

### 2. Raise retrieval depth and concurrency

Create a new YAML (copy `quick.yaml`) and point `seed_data` / outputs at the full paths. Paper / upstream settings vs sample defaults:

| Knob | Paper / upstream | Sample `quick.yaml` |
| --- | --- | --- |
| Seed size | ~24k → ~14k after EM filter | `3` |
| `top_k_passages` | `20` (+1 pseudo) | `3` |
| `alpha` | `0.5` | already `0.5` |
| Generator | Llama3-8B (vLLM) | `qwen/qwen3.5-flash-02-23` |
| `temperature` / `max_tokens` | `0.0` / `256` | already match |
| Gain backend | HF contrastive PPL (Eq. 4–5) | F1-contrastive proxy |
| `workers` | batched / vLLM | raise above `1` for throughput |

### 3. Prefer paper-scale contrastive PPL (optional fidelity)

Paper / upstream compute \(\mathrm{PPL}_{CD}\) from local causal-LM logits with contrastive decoding. This repo uses an **F1-contrastive stand-in**:

\[\mathrm{PPL}_{CD}=\exp\bigl(\max(0,1-F1_{c})+\alpha\cdot\max(0,F1_{\emptyset}-F1_{c})\bigr)\]

For a closer match, replace `lib/gain.py` with logit-level contrastive PPL while keeping the same filter and \(v=-\log(\mathrm{PPL}_{CD}+1)\) selector transform.

### 4. Use paper-scale generators

Point `model` at a strong OpenAI-compatible endpoint (Llama3-8B-class or better). Raise `workers` for throughput. Prefer temperature `0.0` for answer generations as in the upstream vLLM setup.

### 5. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Contriever / FAISS / Wikipedia indexing
- BGE-reranker fine-tuning / DeepSpeed (selector KD training)
- Inference-time selector + RAG generation evaluation on 6 datasets
- Full HotpotQA / WebQuestions packaging and sampling

Also known stand-ins vs the paper: fixture `ctxs` instead of live Contriever retrieval; F1-contrastive `PPL_CD` instead of HF contrastive decoding PPL; empty pseudo-passage title (matches upstream).
