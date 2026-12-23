# sbp

**Paper:** Synthetic Bootstrapped Pretraining  
**Authors:** Zitong Yang, Aonan Zhang, Hong Liu, Tatsunori Hashimoto, Emmanuel Candès, Chong Wang, Ruoming Pang (Apple / Stanford University)  
**arXiv:** [https://arxiv.org/abs/2509.15248](https://arxiv.org/abs/2509.15248)  
**GitHub:** none (this project is built from the paper)

## Pipeline description

This project implements the paper’s **SBP data-synthesis** recipe. Given a document corpus, it retrieves nearest-neighbor document pairs, conditionally synthesizes a related companion document from each seed (an LLM stand-in for \(p(d_{\text{new}}\mid d_{\text{seed}})\)), filters paraphrases and failed relevance / factuality judges, and writes kept synthetic documents as JSONL for bootstrapped pretraining mixtures.

Stages:

1. **Load inputs** — source docs (`id`, `text`).
2. **Nearest-neighbor pairing** — TF-IDF cosine retrieval; keep undirected pairs whose best-neighbor score is ≥ `similarity_threshold`, capped by `max_pairs`. Write `pairs.jsonl`.
3. **Conditional synthesis** — LLM writes a new related document from the seed (neighbor text is a style/content hint). Parse `{title, text, core_concept}`.
4. **Repetition filter** — reject if token Jaccard vs seed or neighbor is ≥ `repetition_jaccard`.
5. **Judge filter** — LLM scores `relevant` and `factual_ok`; keep only when both are true.
6. **Emit** — kept rows to `synthetic_docs.jsonl`; failures and rejects to `rejected.jsonl`.

It does **not** train the paper’s conditional synthesizer LM, run ANN over DCLM-scale embeddings, or jointly pretrain at paper scale.

## Example walkthrough (one seed document)

Below is one real path from `quick.yaml` for source `transformer_intro`. Pairing in stage 2 is deterministic on the fixture. LLM strings can vary across runs.

### 1. Load inputs

```json
{
  "id": "transformer_intro",
  "text": "The Transformer architecture replaces recurrence with self-attention. Multi-head attention lets the model jointly attend to information from different representation subspaces. Positional encodings inject order information into otherwise permutation-invariant attention. Transformers enabled large-scale parallel training for language models."
}
```

The same fixture also contains `attention_is_all`, `python_list_basics`, `python_sort_docs`, `photosynthesis`, and `plant_chloroplast`.

### 2. Nearest-neighbor pairing → `pairs.jsonl`

With `similarity_threshold: 0.15` and `max_pairs: 3`, the fixture yields three pairs (score order):

```json
{
  "doc1_id": "transformer_intro",
  "doc2_id": "attention_is_all",
  "similarity": 0.25965515147715496
}
```

```json
{
  "doc1_id": "photosynthesis",
  "doc2_id": "plant_chloroplast",
  "similarity": 0.20996723550850652
}
```

```json
{
  "doc1_id": "python_list_basics",
  "doc2_id": "python_sort_docs",
  "similarity": 0.17367015246913597
}
```

For the walkthrough pair, synthesis treats the lower-index doc as seed (`transformer_intro`) and the other as neighbor (`attention_is_all`).

### 3–5. Synthesize, repetition filter, judge

With `syntheses_per_pair: 1`, the synthesizer is prompted with the seed and neighbor texts. A kept row requires Jaccard below `repetition_jaccard` against both source texts, then a judge object with `relevant` and `factual_ok` both true. This smoke run kept all 3 pairs.

### 6. Emit → `synthetic_docs.jsonl`

```json
{
  "id": "transformer_intro__synth0",
  "seed_id": "transformer_intro",
  "neighbor_id": "attention_is_all",
  "similarity": 0.25965515147715496,
  "title": "Foundations of the Transformer Mechanism",
  "core_concept": "Self-attention mechanism enabling parallel sequence modeling",
  "text": "The Transformer model revolutionized sequence processing by eliminating recurrent structures in favor of self-attention mechanisms. This shift allows models to process entire sequences simultaneously, drastically improving training efficiency on parallel hardware. Within this architecture, multi-head attention enables the system to capture diverse relationships across different subspaces by projecting inputs into multiple query, key, and value vectors. ..."
}
```

Rejected synthesis / repetition / judge rows go to `rejected.jsonl`. Intermediate `model` / `generated_at` are omitted here.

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

From `sbp/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (6 fixture docs → up to 3 NN pairs → 1 synthesis per pair)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Per-pair synthesis or judge failures are logged and written to `rejected.jsonl`; other pairs continue. Exit code 1 if no pairs are found or no synthetic documents are kept.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (6 short mock docs, TF-IDF retrieval, `max_pairs: 3`, `syntheses_per_pair: 1`, flash chat model). The paper retrieves neighbors over a large pretraining corpus and trains a conditional synthesizer. To approximate that **data-generation** pipeline (not synthesizer training or joint pretraining), do the following.

### 1. Prepare a full source corpus

Replace `documents.jsonl` with the target pretraining documents (schema: `id`, `text`). Full DCLM-scale dumps are not shipped.

### 2. Raise generation knobs

Create a new YAML (copy `quick.yaml`) and point paths at the full corpus. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| corpus | large pretraining corpus | 6 mock docs |
| NN retrieval | embedding ANN | TF-IDF cosine |
| synthesizer | trained conditional LM | OpenAI-compatible chat (`qwen/qwen3.5-flash-02-23`) |
| `similarity_threshold` | paper retrieval cutoff | `0.15` |
| `max_pairs` | large | `3` |
| `syntheses_per_pair` | multi | `1` |
| `synth_max_tokens` / `judge_max_tokens` | long documents | `1024` / `512` |

Raise `max_pairs`, `syntheses_per_pair`, and token budgets; point `model` at a strong OpenAI-compatible endpoint.

### 3. Prefer strong text endpoints

Point `OPENAI_BASE_URL` / `model` at OpenRouter or a local vLLM OpenAI-compatible server. `workers` is accepted by the config loader; this quick-run loop is serial.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Training the conditional synthesizer LM
- Embedding ANN retrieval at corpus scale
- Joint large-scale pretraining / mixture training
- Paper evals and ablations

Also known stand-ins vs the paper: TF-IDF cosine instead of embedding ANN; flash chat model as \(p(d_{\text{new}}\mid d_{\text{seed}})\); tiny pair and synthesis counts on the smoke fixture.
