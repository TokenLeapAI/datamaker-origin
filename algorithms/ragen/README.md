# ragen

**Paper:** Domain-Specific Data Generation Framework for RAG Adaptation  
**Authors:** Chris Xing Tian, Weihao Xie, Zhen Chen, Hui Liu, Zhengyuan Yi, Haoliang Li, Shiqi Wang, Siwei Ma (Peng Cheng Laboratory / City University of Hong Kong / Peking University)  
**Venue:** ACL 2026 (Findings)  
**arXiv:** [https://arxiv.org/abs/2510.11217](https://arxiv.org/abs/2510.11217)  
**GitHub:** [https://github.com/txsing/RAGen](https://github.com/txsing/RAGen)

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s **RAGen domain QAC generation** path. Given domain documents, it chunks text, extracts chunk concepts, fuses document-level concepts, builds evidence stems, generates single- and multi-stem QA, attaches distractor contexts, and writes a train / eval split.

Stages:

1. **Chunk documents** — `documents.jsonl`. Split paragraphs; the runner currently chunks with `group=1`, so each paragraph is its own chunk → `chunks.jsonl`.
2. **Chunk-level concepts** — prompt `prompts/concept_extract.md` → `chunk_concepts.jsonl`.
3. **Document concepts** — hash unique concept strings to 32-d vectors and K-means them into `n_clusters` representatives → `doc_concepts.json`.
4. **Evidence stems** — rank chunks by token overlap with each document concept, keep `top_chunks`, and take a sentence window of size `window` → `stems.jsonl`.
5. **Single-stem QA** — for the first `max_single` stems, prompt `prompts/single_stem.md`. Keep items with question and answer; evidence ids must exist on the stem. One evidence id is labeled `fully_supportive`; multiple ids are `partial_supportive` → `qa_single.jsonl`.
6. **Multi-stem QA** — if at least two stems exist, prompt `prompts/multi_stem.md` on the first two. Keep at most one item whose evidence ids are valid and whose question / answer mentions both concepts → `qa_multi.jsonl`.
7. **Distractor contexts** — prompt `prompts/distractor.md` for a `distractive` passage, then add one unused neighboring-safe stem as `irrelevant` → `qa_with_contexts.jsonl`.
8. **Split** — the last item is `eval` when more than one item exists; earlier items are `train`. `final.jsonl` contains both splits; `eval.jsonl` contains only the eval row. Neighbor exclusion for multi-stem `irrelevant` contexts concatenates digits from prefixed ids such as `TOPIC-1-EVIDENCE-2`, so the gold chunk can reappear as the irrelevant passage.

It does **not** fine-tune retrievers or generators, or download PPFS / TradePolicy / QASPER.

## Example walkthrough (one maize-permit question)

Real `quick.yaml` smoke run (`run-20261224-172826`). Extracted concepts and generated questions can vary across runs.

### 1. Load inputs

```json
{
  "id": "FOOD1",
  "text": "Community grain banks store surplus maize after the autumn harvest. In the 2024 pilot, 18 villages stored 420 tons and cut lean-season losses by 35 percent. ..."
}
```

The fixture has one food-security document. Paragraph chunking produced three chunks.

### 2–4. Concepts and stems → `stems.jsonl`

Document concepts were `Domestic stocks coverage threshold` and `Freeze on new permits`. Each stem kept the top two overlapping chunks.

### 5–8. QA, distractors, split → `final.jsonl`

Four single-stem items and one multi-stem item were kept. `ragen-5` was labeled `eval`. One train record:

```json
{
  "id": "ragen-1",
  "split": "train",
  "question": "Under what specific condition regarding domestic stocks are cross-border maize permits issued?",
  "answer": "Cross-border maize permits are issued only when domestic stocks cover 90 days of school meals.",
  "level": "C1",
  "metadata": {
    "concept": "Domestic stocks coverage threshold",
    "doc_idx": "FOOD1",
    "ev_idxs": ["EVIDENCE-2"],
    "kind": "single"
  }
}
```

Contexts on that row were `fully_supportive`, `distractive`, and `irrelevant`. `run_summary.json`: `"chunks": 3`, `"stems": 2`, `"single": 4`, `"multi": 1`, `"final": 5`.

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

From `ragen/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (1 domain doc → 3 chunks → 2 concepts → single/multi QA → distractors)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory. If `final.jsonl` is empty, the run exits with code 1.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (1 mock document, 2 concept clusters, flash chat extractor / generator). The paper builds thousands of questions for PPFS, TradePolicy, BusinessAI, and QASPER with GPT-4o, Ada embeddings, and BGE reranking. To approximate that **data-generation** path (not retriever / LLM fine-tuning), do the following.

### 1. Prepare domain documents

Replace `documents.jsonl` with domain rows (`id`, `text`). Full PPFS / TradePolicy dumps are not shipped here. Public pipeline code is at [txsing/RAGen](https://github.com/txsing/RAGen).

### 2. Raise concept and stem knobs

Create a new YAML (copy `quick.yaml`) and point `documents` at the full file. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| documents | domain corpora | 1 mock document |
| chunking | ~1024 tokens, 200 overlap | paragraph chunks |
| concept embeddings | OpenAI Ada | 32-d hashed concept vectors |
| `n_clusters` | ~15 | `2` |
| retrieval | BGE reranker | token-overlap ranking |
| generator | GPT-4o | `qwen/qwen3.5-flash-02-23` |
| multi-stem | ℓ ≤ 2 | first two stems, at most 1 item |

Raise `n_clusters` and `max_single`. Point `model` at a strong generator.

### 3. Prefer dense retrieval

This stand-in ranks chunks by token overlap. Paper evidence assembly uses a retriever-reranker.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Contrastive retriever fine-tuning
- LLM LoRA adaptation
- Recall@K / ROUGE / BERTScore evaluation
- Full PPFS / TradePolicy / BusinessAI / QASPER generation

Also known stand-ins vs the paper: paragraph chunking; hashed concept vectors instead of Ada embeddings; token-overlap stems instead of BGE reranking; one multi-stem item; last generated row as the eval split.
