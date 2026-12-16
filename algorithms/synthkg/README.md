# SynthKG (synthkg)

Minimal quick-run reimplementation of the **document knowledge-graph synthesis** pipeline from
[Scaling Knowledge Graph Construction through Synthetic Data Generation and Distillation](https://arxiv.org/abs/2410.16597)
(Choubey et al.). Code was not released; implemented from the paper description.

From tiny documents, this project:

1. Chunks documents
2. Decontextualizes chunks with an LLM
3. Extracts entities
4. Extracts proposition triplets
5. Applies a lightweight ROUGE-style filter and emits KG JSONL

It does **not** train Distill-SynthKG or a graph retriever.


## Supported tasks

- Document → decontextualized propositions / entity–relation triplets for KG construction

## Prerequisites

- Python 3.10+
- OpenRouter API key via `OpenAI-compatible client (`OPENAI_API_KEY`, default OpenRouter base URL)`

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here
```

## Run

```bash
python3 run.py --config io_data/config/quick.yaml
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

## Configuration

| Key | Paper / source | Quick |
|-----|----------------|-------|
| docs | large corpus | tiny `documents.jsonl` |
| chunking | paper chunker | `max_chars_per_chunk` |
| filter | quality / ROUGE-style | `rouge1_threshold` |
| model | paper LLM | `qwen/qwen3.5-flash-02-23` |
| `max_docs` | large | small |

CLI: **`--print-llm-io`** (off by default).

## Input / output

**Input:** `documents.jsonl` (`id`, `text`).

**Output:** `run-<timestamp>/` with KG/triplet outputs (`kg_output`), `rejected.jsonl`, `run_summary.json`, `run.log`.

## Error handling

- Per-chunk LLM/parse failures are logged and skipped.
- Exit code 1 if no KG records are kept.
