# SBP (sbp)

Minimal quick-run reimplementation of the **data synthesis** portion of
[Synthetic Bootstrapped Pretraining](https://arxiv.org/abs/2509.15248) (Yang et al.).

From a tiny document fixture, this project:

1. Finds nearest-neighbor document pairs (similarity threshold)
2. Conditionally synthesizes related documents with an LLM (stand-in for \(p(d_2\mid d_1)\))
3. Filters by repetition / LLM relevance–factuality judges
4. Emits synthetic companion documents JSONL

It does **not** train the conditional synthesizer LM or run joint large-scale pretraining.


## Supported tasks

- Related-document synthesis for synthetic bootstrapped pretraining corpora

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
| corpus | DCLM-scale | tiny `documents.jsonl` |
| NN retrieval | Qwen3-Embedding ANN | TF-IDF cosine |
| synthesizer | trained conditional LM | OpenRouter chat |
| `max_pairs` | large | small |
| `syntheses_per_pair` | multi | 1–2 |
| model | paper LM | `qwen/qwen3.5-flash-02-23` |

CLI: **`--print-llm-io`** (off by default).

## Input / output

**Input:** `documents.jsonl` (`id`, `text`).

**Output:** `run-<timestamp>/` with `pairs.jsonl`, `synthetic.jsonl`, `rejected.jsonl`, `run_summary.json`, `run.log`.

## Error handling

- Per-pair synthesis/judge failures are logged and skipped.
- Exit code 1 if no synthetic docs are kept.
