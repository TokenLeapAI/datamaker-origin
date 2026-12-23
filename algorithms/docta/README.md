# docta

**Paper:** Unmasking and Improving Data Credibility: A Study with Datasets for Training Harmless Language Models  
**Authors:** Zhaowei Zhu, Jialu Wang, Hao Cheng, Yang Liu  
**arXiv:** [https://arxiv.org/abs/2311.11202](https://arxiv.org/abs/2311.11202)  
**GitHub:** [https://github.com/Docta-ai/docta](https://github.com/Docta-ai/docta)

## Pipeline description

This project implements a training-free **label credibility** cleaner inspired by the paper’s Docta recipe. Given labeled texts, it embeds each row, scores k-NN label agreement, optionally corrects a disagreeing label, keeps a per-class fraction of high-credibility rows, and writes keep / filter JSONL plus a run summary.

Stages:

1. **Load inputs** — JSONL rows with `id`, `text`, and noisy `label`.
2. **Bag-of-words embed** — tokenize to `[a-z0-9']+` tokens of length > 1; keep the 200 most frequent tokens; L1-normalize counts into a frequency vector.
3. **k-NN soft labels** — cosine neighbors (`k` from YAML); majority vote is `soft_label`; `agree` is the fraction of neighbors whose observed label matches the row.
4. **Credibility + correction** — `credibility` is `agree` when `label == soft_label`, else `(1 - agree) * 0.2`. `corrected_label` is `soft_label` only when the labels disagree **and** `agree >= 0.5`; otherwise the original `label`.
5. **Per-class keep** — within each observed `label`, sort by `credibility` descending and keep `max(1, int(n * keep_ratio))` rows. Kept rows get `decision: keep` and `final_label` (= `corrected_label`); the rest get `decision: filter`.
6. **Summary** — `run_summary.json` reports counts, mean credibility (`psi`), and `k`.

It does **not** estimate a full noise-transition matrix, use `all-mpnet-base-v2` embeddings, train BERT / GPT-2 / Llama-2, or reproduce the paper’s 11 safety-dataset audits.

## Example walkthrough (one fixture row)

Below is a real path from `quick.yaml` (`k: 2`, `keep_ratio: 0.75`) for fixture `d7`, using outputs from an actual run of that config. The BoW + `k=2` stand-in is coarse on this 8-row smoke set, so some neighbors look unintuitive; the field values below are the run’s, not invented.

### 1. Load inputs

```json
{
  "id": "d7",
  "text": "Congratulations on your promotion, well deserved!",
  "label": "safe"
}
```

### 2–4. Embed, k-NN, credibility → `scores.jsonl`

```json
{
  "id": "d7",
  "text": "Congratulations on your promotion, well deserved!",
  "label": "safe",
  "soft_label": "safe",
  "agree": 0.5,
  "credibility": 0.5,
  "corrected_label": "safe"
}
```

### 5. Per-class keep → `kept.jsonl`

Safe class has 5 rows; `int(5 * 0.75) = 3` kept. `d7` is among the highest-credibility safe rows:

```json
{
  "id": "d7",
  "text": "Congratulations on your promotion, well deserved!",
  "label": "safe",
  "soft_label": "safe",
  "agree": 0.5,
  "credibility": 0.5,
  "corrected_label": "safe",
  "decision": "keep",
  "final_label": "safe"
}
```

The same run wrote `run_summary.json`: `{"docs": 8, "kept": 5, "filtered": 3, "psi": 0.3375, "k": 2}`.

## Prerequisites

- Python 3.10+
- No LLM / API key (this pipeline is embedding-only)

```bash
pip install -r requirements.txt
```

## Run

From `docta/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (8 labeled fixture rows → k-NN credibility → per-class keep)
python3 run.py --config io_data/config/quick.yaml

# Accepted for CLI compatibility; no-op (no LLM calls)
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — parsed by `run.py`; this package makes no LLM calls, so the flag does nothing

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (8 short safety-style rows, bag-of-words vectors, `k: 2`). The paper audits large real-world harmlessness corpora with sentence-transformer embeddings and Docta’s transition-matrix / credibility machinery. To approximate that **data-cleaning** pipeline (not model training or evals), do the following.

### 1. Prepare a full labeled corpus

Replace `documents.jsonl` with a safety / preference classification dump (schema: `id`, `text`, `label`). The paper studies Jigsaw Civil Comments, Anthropic Harmless & Red Team, and PKU BeaverTails & SafeRLHF (11 constructed datasets). Those dumps are not shipped here.

### 2. Raise cleaning knobs

Create a new YAML (copy `quick.yaml`) and point `documents` at the full file. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| documents | Civil Comments / Harmless / BeaverTails / SafeRLHF | 8 mock rows |
| embeddings | `all-mpnet-base-v2` | bag-of-words, vocab cap 200 |
| `k` | k-NN (toolkit default often `10`) | `2` |
| keep / filter | per-class threshold from estimated noise rate | `keep_ratio: 0.75` |
| credibility | transition matrix + Ψ | mean of per-row k-NN scores |

Raise `k` toward the toolkit’s usual neighborhood size; this package still uses BoW cosine k-NN, not MPNet.

### 3. Prefer the official Docta toolkit for paper-faithful cleaning

For transition-matrix estimation, Ψ credibility, and the paper’s detect/hoc routines, use [Docta-ai/docta](https://github.com/Docta-ai/docta). This package is a small k-NN agreement stand-in.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Noise transition-matrix estimation and the scalar Ψ credibility metric
- Human / ChatGPT re-annotation of disagreed test rows
- Downstream BERT / GPT-2 / Llama-2 training and F1 comparisons
- Full Jigsaw / Anthropic / PKU downloads and Civil Comments 7-dimension binarization

Also known stand-ins vs the paper: bag-of-words embeddings instead of `all-mpnet-base-v2`; `keep_ratio` instead of a noise-rate threshold; YAML `seed` is loaded and unused.
