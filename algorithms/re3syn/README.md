# re3syn

**Paper:** Re3Syn: A Dependency-Based Data Synthesis Framework for Long-Context Post-training  
**Authors:** Zhiyang Zhang, Ziqiang Liu, Huiming Wang, Renke Shan, Li Kuang, Lu Wang, De Wen Soh (Central South University / SIAT / SUTD)  
**Venue:** ACL 2025  
**GitHub:** [https://github.com/ZY0025/RE3SYN](https://github.com/ZY0025/RE3SYN)

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s Re3Syn long-context packing path. Given short documents, it builds a bag-of-words similarity graph, greedily orders similar documents, scores pairwise dependency with a corpus bigram LM, removes cycles, reorders each batch, and packs the new order into short contexts.

Stages:

1. **Load documents** — `documents.jsonl` (`doc_id`, `text`).
2. **Similarity graph** — tokenize, bag-of-words cosine, keep the top `k` neighbors per document.
3. **Greedy similarity search** — start from a seeded random remaining document, then repeatedly jump to the first still-unused neighbor. Split the sequence into batches of `batch_size`.
4. **Dependency recognition** — fit an add-`k` bigram LM on the fixture. For every pair in a batch, sample `n_chunks` chunks of `chunk_size` tokens and compare perplexity of both concatenation orders. Lower perplexity means that order should come first. Equal perplexity writes a tie edge in input order.
5. **Dependency-based reorder** — remove the weakest edge on each cycle, then topological-sort, preferring nodes with higher original out-degree.
6. **Concatenate and split** — pack the reordered documents until adding the next document would exceed `context_tokens`. Write `final.jsonl` contexts.

It does **not** download FineWeb, run FAISS embedding retrieval, score pairs with a neural LM, or post-train a long-context model. This package makes **no LLM calls**; `--print-llm-io` only logs that fact.

## Example walkthrough (batch 0)

Real `quick.yaml` smoke run (`run-20261224-145139`). Greedy order depends on `seed`.

### 1. Load inputs

The fixture has six short documents: three astronomy notes (`d1`–`d3`) and three city / bakery notes (`d4`–`d6`).

```json
{
  "doc_id": "d1",
  "text": "The James Webb Space Telescope observed a distant galaxy whose redshift implies light left more than 13 billion years ago. Astronomers used infrared spectroscopy to measure hydrogen emission lines."
}
```

### 2–3. Similarity order and batches

On this run the greedy sequence started at `d6` and continued `d6, d5, d4, d2, d1, d3`. Bag-of-words neighbors can rank mixed-topic documents highly; `d1` listed civic `d6` first. `batch_size: 6` produced one batch containing every document. Fixture documents are shorter than 32 tokens, so pair perplexity used one 16-token prefix chunk even though `n_chunks: 2`.

### 4–5. Dependency reorder

Cycle removal dropped two weak edges involving `d2`. The reordered batch was `d6, d1, d3, d5, d4, d2`.

### 6. Pack contexts → `final.jsonl`

`context_tokens: 80` split that order into three contexts:

```json
{
  "context_id": "b0-c0",
  "batch_id": 0,
  "doc_ids": ["d6", "d1", "d3"],
  "n_tokens": 78,
  "text": "The bakery later announced a partnership with the bike-lane project ...\n\nThe James Webb Space Telescope observed a distant galaxy ...\n\nStar-formation rates in early galaxies help test reionization models. ..."
}
```

The other contexts were `d5+d4` (`n_tokens` 55) and `d2` alone (`n_tokens` 31).

`run_summary.json`: `"docs": 6`, `"batches": 1`, `"contexts": 3`, `"k": 3`, `"batch_size": 6`, `"context_tokens": 80`.

## Prerequisites

- Python 3.10+
- No API key is required

```bash
pip install -r requirements.txt
```

## Run

From `re3syn/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (6 docs → similarity order → dependency reorder → packed contexts)
python3 run.py --config io_data/config/quick.yaml

# Accepted, but this pipeline has no LLM calls
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — logs that Re3Syn has no LLM calls; off by default

Each invocation writes a fresh `run-<timestamp>/` directory.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (6 mock documents, `k: 3`, `batch_size: 6`, `context_tokens: 80`, bigram dependency LM). The paper retrieves FineWeb-scale documents and packs 32K-token contexts. To approximate that **data-synthesis** path (not post-training), do the following.

### 1. Prepare short documents

Replace `documents.jsonl` with short corpus segments (`doc_id`, `text`). Official code is at [ZY0025/RE3SYN](https://github.com/ZY0025/RE3SYN). FineWeb dumps are not shipped here.

### 2. Raise packing knobs

Create a new YAML (copy `quick.yaml`) and point `documents` at the full file. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| documents | FineWeb sample, 40B tokens | 6 mock docs |
| retrieval | embedding model + FAISS, `k=10` | bag-of-words cosine, `k: 3` |
| `batch_size` | 128 | `6` |
| dependency LM | small neural LM | add-k bigram LM |
| chunks | 4 chunks × 128 tokens | `n_chunks: 2`, `chunk_size: 16` |
| context length | 32K tokens | `context_tokens: 80` |

Raise `k`, `batch_size`, chunk settings, and `context_tokens`. The current code stays lexical / bigram even at larger scale.

### 3. Prefer neural dependency scoring

This stand-in never loads a neural perplexity model.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- FineWeb download and 40B-token sampling
- FAISS embedding retrieval
- Neural pairwise perplexity
- Long-context post-training and evals

Also known stand-ins vs the paper: bag-of-words neighbors; bigram PPL; tiny smoke context window.
