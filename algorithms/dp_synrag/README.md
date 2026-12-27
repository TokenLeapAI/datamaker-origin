# dp_synrag

**Paper:** Differentially Private Synthetic Text Generation for Retrieval-Augmented Generation (RAG)  
**Authors:** Junki Mori, Kazuya Kakizaki, Taiki Miyagawa, Jun Sakuma (NEC Corporation / Institute of Science Tokyo / RIKEN AIP)  
**Venue:** ACL 2026 (Findings)  
**arXiv:** [https://arxiv.org/abs/2510.06719](https://arxiv.org/abs/2510.06719)  
**GitHub:** none (the paper’s experiments use [sarus-tech/dp-rag](https://github.com/sarus-tech/dp-rag) as a baseline framework; no DP-SynRAG code URL is listed)

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s **DP-SynRAG synthetic RAG database** path. Given private notes, it extracts keywords, builds a noisy histogram, soft-clusters documents, retrieves embedding subsets, privately aggregates rephrases by clipped token counts, and keeps texts that pass an LLM self-filter.

Stages:

1. **Load and preprocess** — `private_docs.jsonl`. Use `text` when present; otherwise convert a MovieLens-style `profile` / `favorites` row with `movielens_to_text` → `loaded.jsonl` and `documents.jsonl`.
2. **Keyword extraction** — prompt `prompts/keywords.md` for `keywords_k` keywords. Fall back to document tokens if the JSON parse is short → `keywords.jsonl`.
3. **Noisy histogram and soft clustering** — add Gaussian noise `sigma_h` to keyword counts, take the top `clusters_r` keywords, and assign each document to at most `overlap_l` clusters. Cluster assignment walks top keywords from least to most frequent and also matches the keyword against document text → `histogram.json` and `clusters.jsonl`.
4. **Embedding retrieval** — hash documents to 64-d vectors, **sum** member vectors (the code names this `mean` but does not divide by cluster size), add Gaussian noise `sigma_mu`, and keep documents whose cosine against that unnormalized sum is **>** a threshold chosen by a discrete exponential mechanism aimed at `retrieve_k`. Similarities can exceed `1`, so a threshold of `1.0` can still keep every member. `retrieve_k` is a target count, not a hard top-k cap. If none pass, keep the nearest document → `subsets.jsonl`.
5. **Private prediction** — prompt `prompts/rephrase.md` for each subset document, then sample up to `synth_tokens` tokens from clipped per-position counts → `rephrases.jsonl` and `synthetic_raw.jsonl`.
6. **Self-filtering** — prompt `prompts/filter.md` with `task`. Keep rows whose response contains `YES`. If none survive, keep the longest synthetic text as a fallback → `filter_decisions.jsonl` and `final.jsonl`.

It does **not** compute a formal zCDP accountant, use SentenceTransformer embeddings, clip LLM logits, or run query-time RAG evaluation.

## Example walkthrough (one limb-weakness cluster)

Real `quick.yaml` smoke run (`run-20261224-171202`). Keywords, noisy counts, and synthetic text can vary across runs.

### 1. Load inputs

```json
{
  "id": "med-3",
  "text": "Patient Priya Sen has sudden limb weakness, uncontrolled gas release, and a tingling sensation..."
}
```

The fixture has four fictitious medical notes and one MovieLens-style profile (`ml-1`).

### 2–4. Keywords, clusters, subsets → `subsets.jsonl`

Each document received four keywords. The noisy top-3 cluster keywords were `limb weakness`, `doozy drops`, and `nimbus tablets`. `ml-1` did not join those clusters. Retrieval kept both members of each cluster.

### 5–6. Rephrase aggregation and filter → `final.jsonl`

All three synthetic notes received `YES` from the self-filter. One kept record:

```json
{
  "id": "synth-1",
  "cluster_keyword": "limb weakness",
  "subset_ids": ["med-3", "med-4"],
  "text": "A patient presented with sudden limb weakness, uncontrolled gas release, and a in the left the passage. nasal passage. diagnosed Flibberflamia Frigibulitis and Frigibulitis, Nimbus Tablets. treatment plan involves Nimbus Tablets.",
  "filter_response": "YES"
}
```

`run_summary.json`: `"loaded": 5`, `"documents": 5`, `"clusters": 3`, `"subsets": 3`, `"synthetic_raw": 3`, `"final": 3`.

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

From `dp_synrag/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (5 private notes → keywords → noisy clusters → rephrase aggregate → self-filter)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory. If `final.jsonl` is empty, the run exits with code 1.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (5 mock private notes, 3 clusters, flash chat keyword / rephrase / filter). The paper builds synthetic RAG databases for Medical Synth (8,000 docs), MovieLens (4,083), and SearchQA (7,054) with `epsilon_total = 10`. To approximate that **synthetic-database** path (not query-time DP-RAG), do the following.

### 1. Prepare private documents

Replace `private_docs.jsonl` with private rows (`id`, `text`, or MovieLens-style `name` / `profile` / `favorites`). Full Medical Synth / MovieLens / SearchQA dumps are not shipped here.

### 2. Raise clustering and generation knobs

Create a new YAML (copy `quick.yaml`) and point `documents` at the full file. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| documents | Medical Synth / MovieLens / SearchQA | 5 mock notes |
| keyword / rephrase / filter | Phi-4-mini / Gemma-2 / Llama-3.1 | `qwen/qwen3.5-flash-02-23` |
| embeddings | multi-qa-mpnet-base-dot-v1 | 64-d hashed tokens |
| private prediction | clipped next-token logits | clipped token-count votes |
| `keywords_k` / `clusters_r` / `overlap_l` | paper K / R / L | `4` / `3` / `2` |
| privacy budget | `epsilon_total = 10` | noise scales `sigma_h`, `sigma_mu`, `eps_theta` only |

Raise `clusters_r` and `synth_tokens`. Point `model` at a capable instruction model.

### 3. Prefer a real privacy accountant

Noise here is a teaching stand-in. Paper privacy uses zCDP with overlapping parallel composition.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Formal zCDP accounting
- SentenceTransformer embeddings and logit-level private prediction
- Query-time RAG evaluation and extraction attacks
- DP-RAG / DP-Synth / Aug-PE baselines

Also known stand-ins vs the paper: hashed embeddings; token-count aggregation instead of clipped logits; no privacy accountant; a longest-text fallback if the self-filter keeps nothing.
