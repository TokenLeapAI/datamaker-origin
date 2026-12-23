# SynthesizRR

**Paper:** SynthesizRR: Generating Diverse Datasets with Retrieval Augmentation  
**Authors:** Abhyuday Divekar, Greg Durrett (Amazon, The University of Texas at Austin)  
**arXiv:** [https://arxiv.org/abs/2405.10040](https://arxiv.org/abs/2405.10040)  
**GitHub:** [https://github.com/amazon-science/synthesizrr](https://github.com/amazon-science/synthesizrr)

## Pipeline description

This project implements the paper’s **SynthesizRR** data-generation recipe (Algorithm 1). Given a tiny labeled seed set and a domain corpus, it retrieves documents per seed, filters by similarity, builds a **RetrICL** demonstration set, runs **task inversion** (context refinement) with a teacher LLM, and writes a synthetic labeled classification JSONL.

Stages:

1. **Load inputs** — seed examples (`id`, `text`, `label`) and corpus docs (`id`, `text`).
2. **Content sourcing** — TF-IDF cosine retrieval per seed (stand-in for Contriever); keep docs with similarity in `[sim_min, sim_max]` up to `expansion_factor`.
3. **RetrICL set** — pair each kept document with its seed covariate as in-context demonstrations.
4. **Task inversion** — prompt the teacher with RetrICL shots + retrieved article + verbalized label to synthesize a new covariate \(\tilde{x}\).
5. **Emit dataset** — write labeled synthetic rows \(\{(\tilde{x}, y)\}\) with provenance ids.

It does **not** train student models, run Self-BLEU / MAUVE, or embed full RealNews corpora.

## Example walkthrough (one seed)

Below is one real path from `quick.yaml` for seed `seed-business-1`, through stages 1–5. Intermediate fields like `model` / `generated_at` are omitted for brevity.

### 1. Load inputs

**Seed:**

```json
{
  "id": "seed-business-1",
  "text": "Tech giant announces major cloud computing partnership with European banks.",
  "label": "Business"
}
```

**Top retrieved corpus doc (kept):**

```json
{
  "id": "corp-biz-2",
  "text": "Another major technology firm announced a cloud computing partnership with investment banks in Europe, focusing on trade platforms, market analytics, and entrepreneurship tools for fintech startups. Industry analysts said the deal could reshape digital banking investments."
}
```

### 2. Content sourcing → `retrieval.jsonl`

```json
{
  "seed_id": "seed-business-1",
  "seed_text": "Tech giant announces major cloud computing partnership with European banks.",
  "label": "Business",
  "corpus_id": "corp-biz-2",
  "retrieved_text": "Another major technology firm announced a cloud computing partnership with investment banks in Europe, focusing on trade platforms, market analytics, and entrepreneurship tools for fintech startups. Industry analysts said the deal could reshape digital banking investments.",
  "rank": 1,
  "score": 0.356162,
  "kept_for_synthesis": true
}
```

### 3. RetrICL set → `retricl.jsonl`

```json
{
  "seed_id": "seed-business-1",
  "seed_text": "Tech giant announces major cloud computing partnership with European banks.",
  "label": "Business",
  "corpus_id": "corp-biz-2",
  "retrieved_text": "Another major technology firm announced a cloud computing partnership with investment banks in Europe, focusing on trade platforms, market analytics, and entrepreneurship tools for fintech startups. Industry analysts said the deal could reshape digital banking investments.",
  "score": 0.356162,
  "rank": 1
}
```

### 4. Task inversion

The teacher sees RetrICL shots (another kept pair, e.g. `corp-biz-1` → the same seed summary) plus the target article `corp-biz-2` and the Business verbalizer, then writes a one-or-two-sentence summary.

### 5. Emit dataset → `synthetic.jsonl`

```json
{
  "id": "seed-business-1__corp-biz-2",
  "text": "A leading tech firm has partnered with European investment banks to deploy cloud-based trade platforms, market analytics, and fintech startup tools—accelerating digital banking innovation, supporting entrepreneurship, and driving strategic investments in Europe’s financial infrastructure. The collaboration signals growing private-sector commitment to modernizing capital markets and enhancing cross-border trade efficiency.",
  "label": "Business",
  "seed_id": "seed-business-1",
  "corpus_id": "corp-biz-2",
  "retrieval_score": 0.356162,
  "retrieval_rank": 1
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

From `synthesizrr/`, pick a sample config. Each run writes under `io_data/output_data/run-<timestamp>/`.

```bash
# Tiny smoke test (4 AG News-style seeds, 9 short corpus docs)
python3 run.py --config io_data/config/quick.yaml

# Include provenance fields (model, generated_at, seed_text, retrieved_text, num_shots)
python3 run.py --config io_data/config/quick.yaml --include-extra-fields

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--include-extra-fields`** — provenance fields in `synthetic.jsonl`
- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Resume: within a run dir, existing `(seed_id, corpus_id)` pairs in `synthetic.jsonl` are skipped (fresh run dir each invocation).

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (4 seeds, 9 short articles, \(K=2\), 1 RetrICL shot). The paper’s data-generation pipeline scales to 50–100 ICL examples per class over RealNews / Amazon product corpora with Contriever retrieval. To approximate that **data-generation** pipeline (not student distillation or diversity metrics), do the following.

### 1. Prepare a full seed set and retrieval corpus

Convert labeled seeds to `seed_examples.jsonl` (`id`, `text`, `label`) and the domain corpus to `corpus.jsonl` (`id`, `text`). Paper uses AG News-style summaries as seeds and a large news / product corpus \(\mathcal{R}\) (e.g. RealNews). This repo only ships the tiny fixtures under `io_data/input_data/`.

Update `label_verbalizer` to match every seed label (paper AG News verbalizations are already in `quick.yaml`).

### 2. Raise retrieval and generation budgets

Create a new YAML (copy `quick.yaml`) and point `seed_data` / `corpus` / outputs at the full paths. Paper / upstream settings vs sample defaults:

| Knob | Paper / upstream | Sample `quick.yaml` |
| --- | --- | --- |
| Seeds / class | 50–100 ICL examples | 1 (4 total) |
| Corpus | RealNews-scale | 9 short articles |
| Retriever | Contriever cosine | TF-IDF cosine stand-in |
| Cosine \((s_\alpha, s_\beta)\) | (0.4, 0.9) | (0.15, 0.95) for TF-IDF fixtures |
| `expansion_factor` \(K\) | dozens | `2` |
| `retrieval_top_k` | large candidate pool | `5` |
| `num_shots` | 3–32 | `1` |
| `max_doc_tokens` \(r_{\max}\) | 500 | `120` |
| `temperature` / `top_p` | `0.95` / `0.9` | already match |
| `workers` | batched / API | raise above `1` for throughput |

If you switch to Contriever (or another dense retriever), restore `sim_min` / `sim_max` to **0.4 / 0.9**. Keep the same keep-top-\(K\) filter interface in `lib/retrieve.py`.

### 3. Use paper-scale generators

Paper teachers are **Llama-2 Chat 13B** and Claude-class models. Point `model` at a strong OpenAI-compatible endpoint (local vLLM or OpenRouter) and raise `workers` for throughput. Prompts in `prompts/` are the upstream AG News SynthesizRR templates.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Student fine-tuning (DeBERTa / DistilBERT distillation)
- FewGen baseline and diversity / quality metrics (Self-BLEU, MAUVE, entity entropy, label preservation)
- Dataset cartography filtering
- Full RealNews / Amazon product corpus packaging
- Ray + fmcore stack; Contriever / BM25 model downloads

Also known stand-ins vs the paper: TF-IDF bag-of-words cosine instead of Contriever; whitespace-token truncation instead of model tokens for \(r_{\max}\).
