# diversity_selection

**Paper:** Harnessing Diversity for Important Data Selection in Pretraining Large Language Models  
**Authors:** Chi Zhang, Huaping Zhong, Kuan Zhang, Chengliang Chai, Rui Wang, Xinlin Zhuang, Tianyi Bai, Jiantao Qiu, Lei Cao, Ju Fan, Ye Yuan, Guoren Wang, Conghui He  
**arXiv:** [https://arxiv.org/abs/2409.16986](https://arxiv.org/abs/2409.16986)  
**GitHub:** [https://github.com/iTheresaApocalypse/Quad](https://github.com/iTheresaApocalypse/Quad) (paper also listed `https://anonymous.4open.science/r/Quad/`)

## Pipeline description

This project implements a **smoke-scale stand-in** of the paper’s **Quad** diversity-aware selection recipe. Given candidate documents and a small reference set, it clusters bag-of-words vectors, iteratively visits the current top clusters, scores a cosine “influence” proxy against the reference mean, and keeps documents whose proxy meets `tau`.

Stages:

1. **Load candidates + reference** — `documents.jsonl` and `reference.jsonl` (`id`, `text`).
2. **Cluster** — build a top-50 token vocabulary from candidates; k-means with `n_clusters` and `seed` (`lib/cluster.py`).
3. **Iterative cluster visits** — for `iterations` rounds, take the `top_clusters` clusters with the highest cluster score `CS`, score every member with the influence proxy, keep ids with `influence >= tau`, then frequency-normalize `CS`.
4. **Fallback + export** — if nothing was kept, keep the top half of all docs by influence. Write `kept.jsonl` / `filtered.jsonl` with `influence` and `decision`.

It does **not** compute attention-layer iHVP influence, embed with BGE, cluster SlimPajama into 10,000 groups, or run the paper’s UCB multi-armed bandit at pretraining scale.

## Example walkthrough (one kept doc, one unvisited doc)

Real `quick.yaml` smoke run (`run-20261223-053751`, `seed: 42`). No LLM.

### 1. Load inputs

```json
{
  "id": "d1",
  "text": "Language models learn syntax from large corpora of natural language text."
}
```

```json
{
  "id": "d6",
  "text": "Pretraining data quality strongly affects downstream zero-shot accuracy."
}
```

Reference fixture: two short LM / benchmark sentences (`r1`, `r2`).

### 2–3. Cluster + visits

Logged cluster sizes: `{1: 1, 0: 6, 2: 1}`. With `top_clusters: 2` and `iterations: 2`, clusters `1` and `0` were visited; cluster `2` was not. `tau` is `0.0`, so visited members with influence `0.0` were kept.

### 4. Export

`d1` was kept:

```json
{
  "id": "d1",
  "text": "Language models learn syntax from large corpora of natural language text.",
  "influence": 0.0,
  "decision": "keep"
}
```

`d6` was filtered (unvisited cluster on this seed; influence is still recorded):

```json
{
  "id": "d6",
  "text": "Pretraining data quality strongly affects downstream zero-shot accuracy.",
  "influence": 0.3333333333333333,
  "decision": "filter"
}
```

On this run, `kept.jsonl` has 7 rows (`d1`–`d5`, `d7`, `d8`); only `d6` is in `filtered.jsonl`. Several kept rows have `influence: 0.0` because the BoW cosine vs the two-sentence reference is zero on this tiny vocab.

## Prerequisites

- Python 3.10+
- No API key (LLM-free)

```bash
pip install -r requirements.txt
```

## Run

From `diversity_selection/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (8 candidate docs + 2 reference docs → cluster / visit / keep)
python3 run.py --config io_data/config/quick.yaml
```

`--print-llm-io` is accepted as a no-op (the pipeline makes no LLM calls).

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (8 candidate docs, 2 reference docs, 3 clusters, bag-of-words influence). The paper’s Quad method clusters ~600M SlimPajama points into 10,000 groups with BGE embeddings, scores attention-aware influence against LAMBADA, and uses a multi-armed bandit to pick 30B tokens. To approximate that **selection** path (not 1.3B pretraining), do the following.

### 1. Prepare a full candidate pool and reference set

Replace `documents.jsonl` with the candidate corpus and `reference.jsonl` with a LAMBADA-style (or task) reference set. Schema for both: `id`, `text`.

### 2. Raise clustering and visit knobs

Create a new YAML (copy `quick.yaml`) and scale:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| candidates | SlimPajama 627B tokens; ~600M clustered points | 8 mock docs |
| embeddings | BAAI/bge-large-en-v1.5 | bag-of-words top-50 vocab |
| `n_clusters` | 10,000 | `3` |
| influence | attention-layer iHVP (TRAK / K-FAC) | cosine vs mean reference vector |
| cluster score | UCB MAB (`α`, visit frequency) | `CS` init 1.0, then frequency-normalized mean reward |
| `tau` | `0.0025` | `0.0` (keeps every visited doc with non-negative proxy) |
| sample fraction `γ` | `0.05` per selected cluster | all members of visited clusters |
| reference | LAMBADA | 2 fixture sentences |

Raise `n_clusters`, `iterations`, and `top_clusters`; set `tau` above `0` if you want a real influence gate. This stand-in still scores every member of a visited cluster rather than a `γ` subsample.

### 3. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- BGE embedding, 10k-way k-means, and SlimPajama-scale clustering
- Attention-layer iHVP / TRAK influence computation
- Full UCB formula, `α`, and `γ` sampling
- 1.3B-parameter pretraining and zero-shot evals
- Official Quad `ihvp_get_info.py` / `quad-data_selection.py` jobs

Also known stand-ins vs the paper: BoW vectors; cosine-to-mean-reference influence; visiting all members of the current top clusters; smoke `tau: 0.0`.
