# synthkg

**Paper:** Scaling Knowledge Graph Construction through Synthetic Data Generation and Distillation  
**Authors:** Prafulla Kumar Choubey, Xin Su, Man Luo, Xiangyu Peng, Caiming Xiong, Tiep Le, Shachar Rosenman, Vasudev Lal, Phil Mui, Ricky Ho, Phillip Howard, Chien-Sheng Wu (Salesforce Research and collaborators)  
**arXiv:** [https://arxiv.org/abs/2410.16597](https://arxiv.org/abs/2410.16597)  
**GitHub:** none (code was not released; implemented from the paper description)

## Pipeline description

This project implements the paper’s **document knowledge-graph synthesis** recipe. Given source documents, it chunks each document, decontextualizes later chunks, extracts entities, extracts proposition / relation triplets, applies a lightweight ROUGE-1 rewrite check, and writes per-document KG JSONL.

Stages:

1. **Load inputs** — source docs (`id`, `text`), capped by `max_docs`.
2. **Chunk** — sentence-aware packing up to `max_chars_per_chunk`.
3. **Decontextualize** — for chunk index ≥ 1, LLM rewrites the chunk using prior context. If token-level ROUGE-1 F1 vs the original chunk is below `rouge1_threshold`, keep the original chunk and log the rewrite to `rejected.jsonl`.
4. **Entity extraction** — LLM returns `{name, type}` entities for the (possibly rewritten) chunk.
5. **Proposition extraction** — LLM returns `{source, predicate, target, proposition}` items given the chunk and entities.
6. **Emit** — one KG row per document in `document_kgs.jsonl` (entities deduped by lowercase name); stage failures go to `rejected.jsonl`.

It does **not** train Distill-SynthKG or a graph retriever.

## Example walkthrough (one source document)

Below is one real path from `quick.yaml` for source `doc_ada`. Chunking in stage 2 is deterministic on the fixture. LLM strings can vary across runs.

### 1. Load inputs

```json
{
  "id": "doc_ada",
  "text": "Ada Lovelace worked with Charles Babbage on the Analytical Engine. She published notes describing an algorithm for the engine. Later historians often call her the first computer programmer. Babbage designed the machine in nineteenth-century England."
}
```

`quick.yaml` sets `max_docs: 2`, so the run also processes `doc_penicillin`.

### 2. Chunk

With `max_chars_per_chunk: 220`, `doc_ada` splits into two chunks:

```text
Ada Lovelace worked with Charles Babbage on the Analytical Engine. She published notes describing an algorithm for the engine. Later historians often call her the first computer programmer.
```

```text
Babbage designed the machine in nineteenth-century England.
```

The first chunk is used as-is. The second chunk is sent through decontextualization with prior context from the first chunk (later truncated to the last 800 characters of accumulated text).

### 3–5. Decontextualize → entities → propositions

Chunk 0 is used as-is. On this smoke run chunk 1 was rewritten from `Babbage designed the machine in nineteenth-century England.` to:

```text
Charles Babbage designed the Analytical Engine in nineteenth-century England.
```

The first chunk then extracted:

```json
{
  "chunk_index": 0,
  "text": "Ada Lovelace worked with Charles Babbage on the Analytical Engine. She published notes describing an algorithm for the engine. Later historians often call her the first computer programmer.",
  "entities": [
    {"name": "Ada Lovelace", "type": "Person"},
    {"name": "Charles Babbage", "type": "Person"},
    {"name": "Analytical Engine", "type": "Technology"},
    {"name": "first computer programmer", "type": "Title"}
  ],
  "relations": [
    {
      "source": "Ada Lovelace",
      "predicate": "worked with",
      "target": "Charles Babbage",
      "proposition": "Ada Lovelace worked with Charles Babbage on the Analytical Engine."
    }
  ]
}
```

### 6. Emit → `document_kgs.jsonl`

```json
{
  "id": "doc_ada",
  "source_text": "Ada Lovelace worked with Charles Babbage on the Analytical Engine. She published notes describing an algorithm for the engine. Later historians often call her the first computer programmer. Babbage designed the machine in nineteenth-century England.",
  "entities": [
    {"name": "Ada Lovelace", "type": "Person"},
    {"name": "Charles Babbage", "type": "Person"},
    {"name": "Analytical Engine", "type": "Technology"},
    {"name": "first computer programmer", "type": "Title"},
    {"name": "nineteenth-century England", "type": "Location"}
  ],
  "relations": [
    {
      "source": "Ada Lovelace",
      "predicate": "worked with",
      "target": "Charles Babbage",
      "proposition": "Ada Lovelace worked with Charles Babbage on the Analytical Engine."
    },
    {
      "source": "Charles Babbage",
      "predicate": "designed",
      "target": "Analytical Engine",
      "proposition": "Charles Babbage designed the Analytical Engine."
    }
  ]
}
```

The full row also stores per-chunk objects plus `model` / `generated_at`; those are omitted above.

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

From `synthkg/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (2 fixture docs → chunk / decontext / entities / propositions)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Per-chunk LLM or parse failures are logged and written to `rejected.jsonl`; the document still emits a KG row (entities / relations may be empty for the failed chunk). Exit code 1 if no KG records are kept.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (2 mock docs, `max_chars_per_chunk: 220`, flash chat model). The paper synthesizes KGs over a large document corpus and distills a smaller KG model. To approximate that **data-generation** pipeline (not distillation or retrieval training), do the following.

### 1. Prepare a full document corpus

Replace `documents.jsonl` with the target documents (schema: `id`, `text`). Full corpora are not shipped.

### 2. Raise generation knobs

Create a new YAML (copy `quick.yaml`) and point paths at the full corpus. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| docs | large corpus | 2 mock docs |
| chunking | paper chunker | `max_chars_per_chunk: 220` |
| filter | quality / ROUGE-style | `rouge1_threshold: 0.5` |
| generator | paper LLM | `qwen/qwen3.5-flash-02-23` |
| `max_docs` | large | `2` |
| `max_tokens` | chunk-scale extraction | `1024` |

Raise `max_docs`, chunk size, and token budgets; point `model` at a strong OpenAI-compatible endpoint.

### 3. Prefer strong text endpoints

Point `OPENAI_BASE_URL` / `model` at OpenRouter or a local vLLM OpenAI-compatible server. `workers` is accepted by the config loader; this quick-run loop is serial. `reasoning` is loaded; this package’s chat helper does not currently forward it.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Distill-SynthKG student training
- Graph retriever training / RAG evals
- Paper-scale corpus synthesis and quality studies

Also known stand-ins vs the paper: flash chat model; character-budget sentence chunking; token-overlap ROUGE-1 F1 as a rewrite fidelity check; tiny `max_docs` on the smoke fixture.
