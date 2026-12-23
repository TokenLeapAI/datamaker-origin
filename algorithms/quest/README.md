# quest

**Paper:** Quest: Query-centric Data Synthesis Approach for Long-context Scaling of Large Language Model  
**Authors:** Chaochen Gao, Xing Wu, Qi Fu, Songlin Hu  
**arXiv:** [https://arxiv.org/abs/2405.19846](https://arxiv.org/abs/2405.19846)  
**GitHub:** [https://github.com/caskcsg/longcontext](https://github.com/caskcsg/longcontext) (authors’ long-context repo; Quest training/data code listing was still pending in a public issue at lookup time)

## Pipeline description

This project implements the paper’s **Quest** query-centric long-context packing recipe. Given short documents, it predicts search-like queries per doc, extracts keywords, builds a keyword inverted index, splits rare vs common keys, and concatenates documents that share a sampled keyword into character-budgeted packs (oversampling rare keys).

Stages:

1. **Load** — documents (`id`, `text`).
2. **Query prediction** — LLM doc2query (`prompts/doc2query.md`) for `queries_per_doc` queries; parse lines and extract up to 3 keywords per query.
3. **Inverted index** — map each unique keyword to the docs that produced it.
4. **Index split** — keywords with fewer than `long_index_min_docs` docs go to the short index; the rest go to the long index.
5. **Sample + concat** — sample a keyword with weight 3 on short-index keys and 1 on long-index keys; shuffle that keyword’s docs and concatenate until `target_chars`, then pad with random unused docs if still short. Write `packs` packs to `packs.jsonl` and `kept.jsonl`.

It does **not** run the doc2query T5 model, RAKE, 32k–1M context training, or Pythia continued pretraining.

## Example walkthrough (one source doc)

Below is one real path from `quick.yaml` for document `d1`. Keyword sampling is seeded (`seed: 42`); LLM queries can vary across runs.

### 1. Load inputs

```json
{"id": "d1", "text": "Photosynthesis converts light energy into chemical energy in plant chloroplasts using chlorophyll."}
```

### 2. Query prediction → `queries.jsonl`

`queries_per_doc: 2`. Keywords are unique, order-preserving, extracted from the parsed queries:

```json
{
  "id": "d1",
  "queries": ["What is photosynthesis?", "How do plants convert light energy into chemical energy?"],
  "keywords": ["photosynthesis", "energy", "chemical", "convert"]
}
```

### 3–4. Inverted index → `inverted_index.json`

On this run most keywords were unique to one doc (`short`). `python` was the shared key:

```json
{
  "all": {"python": ["d3", "d4"], "photosynthesis": ["d1"]},
  "short": {"photosynthesis": ["d1"]},
  "long": {"python": ["d3", "d4"]}
}
```

`long_index_min_docs: 2` puts a key in `long` when at least two docs share it.

### 5. Packs → `packs.jsonl` / `kept.jsonl`

`packs: 3`, `target_chars: 400`. `kept.jsonl` repeats the same pack rows. Pack `p3` sampled `photosynthesis`:

```json
{
  "pack_id": "p3",
  "keyword": "photosynthesis",
  "doc_ids": ["d1", "d2", "d4", "d3", "d5"],
  "text": "Photosynthesis converts light energy into chemical energy in plant chloroplasts using chlorophyll.\n\nChlorophyll absorbs blue and red wavelengths while reflecting green light, giving leaves their color.\n\nList comprehensions in Python provide a concise way to create lists from iterables.\n\nThe Python programming language emphasizes readability and uses significant indentation.\n\nAncient Rome developed extensive road networks that facilitated trade across the Mediterranean.",
  "n_chars": 473
}
```

`n_chars` is `len(text)` from the concatenated pack. Because the keyword’s own docs were shorter than `target_chars`, the packer padded with unused docs.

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

From `quest/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (6 fixture docs → 2 queries each → inverted index → 3 packs)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (6 short docs, 2 queries each, 400-character packs). The paper predicts queries with doc2query, extracts RAKE keywords, and concatenates to 32k–128k (and 1M) token contexts from The Pile. To approximate that **packing** pipeline (not long-context training), do the following.

### 1. Prepare a diverse short-doc corpus

Replace `documents.jsonl` with the source documents (`id`, `text`). Paper experiments start from Pile documents and emit 30B tokens of keyword-indexed long contexts.

### 2. Raise packing knobs

Create a new YAML (copy `quick.yaml`). Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| documents | The Pile (~300B tokens; 30B extracted) | 6 mock docs |
| query model | doc2query (Nogueira et al., 2019) | chat LLM via `prompts/doc2query.md` |
| `queries_per_doc` | `n` queries per document | `2` |
| keywords | RAKE, drop score < 3.0, one representative key | length/frequency tokens, all unique keys kept |
| index split | `split_ratio` 10–30% of keywords as short index | `long_index_min_docs: 2` |
| target length | 32k / 128k / 1M tokens | `target_chars: 400` |
| `packs` | enough concatenations to fill the training budget | `3` |

Raise `queries_per_doc`, `target_chars`, and `packs`, and point `model` at a strong OpenAI-compatible endpoint.

### 3. Prefer strong text endpoints

Point `OPENAI_BASE_URL` / `model` at OpenRouter or a local vLLM OpenAI-compatible server.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- doc2query model inference and long-document segmentation
- RAKE keyword extraction and representative-keyword sampling
- Sampling without replacement across the full training stream
- Pythia 1.4B / 6.9B / 12B continued training and LongBench / Needle-in-a-Haystack evals

Also known stand-ins vs the paper: chat LLM queries instead of doc2query; multi-keyword inverted lists instead of one representative key per doc; character budget instead of token context length.
