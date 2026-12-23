# noise_robust_dedup

**Paper:** Noise-Robust De-Duplication at Scale  
**Authors:** Emily Silcock, Luca D’Amico-Wong, Jinglin Yang, Melissa Dell  
**arXiv:** [https://arxiv.org/abs/2210.04261](https://arxiv.org/abs/2210.04261)  
**GitHub:** [https://github.com/dell-research-harvard/NEWS-COPY](https://github.com/dell-research-harvard/NEWS-COPY)

## Pipeline description

This project implements a **noise-robust neural de-duplication** stand-in. Given noisy news-like documents, a bag-of-words bi-encoder proposes candidate pairs, an LLM cross-encoder scores near-duplicates, union-find merges accepted pairs, and one document is kept per cluster.

Stages:

1. **Load inputs** — documents (`id`, `text`); snapshot to `loaded.jsonl`.
2. **Bi-encoder candidates** — build a 512-term bag-of-words vocab, L2-normalize count vectors, and keep pairs with cosine ≥ `bi_threshold` (`candidate_pairs.jsonl`).
3. **LLM re-rank** — score each candidate with `prompts/rerank.md`. Parse `SCORE: <0-1>` (values &gt; 1 treated as 0–100 then clipped). On parse failure, fall back to `bi_sim`. Keep the pair as an edge if `rerank_score >= rerank_threshold`.
4. **Cluster** — union-find over accepted edges; write `clusters.jsonl`.
5. **Keep one per cluster** — keep the lexicographically first member id; drop the rest with `duplicate_of`.

It does **not** train S-BERT / RoBERTa, run FAISS at 10M scale, build NEWS-COPY labels, or de-duplicate RealNews / C4 patents.

## Example walkthrough (OCR near-duplicate pair)

Below are real fixture records from `quick.yaml` for `n1` and its OCR-noised copy `n2`. Bi-encoder scores are deterministic; LLM re-rank scores can vary across runs.

### 1. Load inputs

```json
{"id": "n1", "text": "President signs new trade bill after lengthy Senate debate in Washington today."}
{"id": "n2", "text": "Presidnt signs new trade bil after lenghty Senate debate in Washngton today."}
```

`n4` is a longer rewrite of the same trade-bill sentence. `n3` and `n5` are unrelated news lines.

### 2. Bi-encoder candidates → `candidate_pairs.jsonl`

```json
{"id_a": "n1", "id_b": "n2", "bi_sim": 0.6666666666666669}
```

The same run also kept `n1`–`n4` (`bi_sim` ≈ 0.894) and `n2`–`n4` (`bi_sim` ≈ 0.596). Pairs below `bi_threshold` (`0.25` in `quick.yaml`) are omitted.

### 3. LLM re-rank → `rerank_scores.jsonl`

```json
{"id_a": "n1", "id_b": "n2", "bi_sim": 0.6666666666666669, "rerank_score": 1.0}
```

On this run the other two candidates scored `0.95`, all above `rerank_threshold: 0.6`.

### 4–5. Cluster and keep → `clusters.jsonl` / `kept.jsonl` / `filtered.jsonl`

```json
{"cluster_id": "n1", "members": ["n1", "n2", "n4"], "size": 3}
```

```json
{"id": "n1", "text": "President signs new trade bill after lengthy Senate debate in Washington today.", "cluster_members": ["n1", "n2", "n4"]}
```

```json
{"id": "n2", "text": "Presidnt signs new trade bil after lenghty Senate debate in Washngton today.", "duplicate_of": "n1"}
```

`n4` was also dropped as `duplicate_of: n1`. `n3` and `n5` stayed as singleton clusters. If no document is kept, the run exits with code 1 (every input id is in some cluster, so this happens only on an empty corpus).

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

From `noise_robust_dedup/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (5 fixture news lines → BoW candidates → LLM re-rank → clusters)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

There is no resume path: a new timestamped run directory is created each time.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (5 short news lines, BoW stand-in, flash chat re-ranker). The paper trains a contrastive bi-encoder and a cross-encoder on NEWS-COPY and de-duplicates millions of noisy articles. To approximate that **curation** pipeline (not model training or NEWS-COPY labeling), do the following.

### 1. Prepare a full noisy corpus

Replace `documents.jsonl` with OCR / abridged / rewritten articles (schema: `id`, `text`).

### 2. Raise curation knobs

Create a new YAML (copy `quick.yaml`) and point paths at the full corpus. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| documents | NEWS-COPY (27,210 docs); 10M-article scale demo | 5 mock news lines |
| bi-encoder | contrastively trained S-BERT | bag-of-words cosine |
| `bi_threshold` | paper re-rank baseline uses 0.92 bi-encoder similarity | `0.25` |
| cross-encoder | RoBERTa-style re-ranker | LLM `SCORE: 0-1` prompt |
| `rerank_threshold` | tuned on NEWS-COPY | `0.6` |
| clustering | connected components of accepted pairs | union-find, keep min id |

Pairwise BoW is O(n²). A paper-scale corpus needs the official bi-encoder / FAISS path, not this smoke stand-in. Point `model` at a strong OpenAI-compatible endpoint if you keep the LLM re-ranker.

### 3. Prefer strong text endpoints

Point `OPENAI_BASE_URL` / `model` at OpenRouter or a local vLLM OpenAI-compatible server.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- NEWS-COPY dataset construction and hand labels
- Contrastive bi-encoder training and RoBERTa cross-encoder training
- FAISS / GPU inference over 10M documents
- RealNews and C4 patent de-duplication case studies
- Hashing / n-gram baselines and ARI evaluation

Also known stand-ins vs the paper: bag-of-words instead of S-BERT; LLM scores instead of a trained cross-encoder; keep the lexicographically first id rather than a paper-specific representative.
