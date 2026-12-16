# Nemotron-CC-Math (nemotron_cc_math)

Minimal quick-run of the **math pretraining curation** pipeline from
[Nemotron-CC-Math: A 133 Billion-Token-Scale High Quality Math Pretraining Dataset](https://arxiv.org/abs/2508.15096)
(Karimi Mahabadi et al.), informed by [NVIDIA-NeMo/Curator](https://github.com/NVIDIA-NeMo/Curator) math tutorials.

From tiny lynx-text-style math page fixtures, this project:

1. LLM-cleans pages (boilerplate removal / LaTeX normalization stand-in)
2. Scores FineMath-like quality (1–5)
3. MinHash near-dedup
4. Decontaminates against tiny benchmark refs
5. Emits a curated math corpus JSONL

It does **not** run Common Crawl WARC/lynx at scale, local Phi-4, or pretraining.


## Supported tasks

- Web math page cleaning + quality filtering + dedup/decontam for pretraining corpora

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
| input | CC → lynx text | fixture lynx-like JSONL |
| cleaner / quality | Phi-4 / FineMath clf | OpenRouter LLM |
| `min_quality` | 3+ / 4+ variants | 2 (fixture-friendly) |
| MinHash | large-scale | tiny thresholded dedup |
| decontam | vs MATH/GSM… | tiny `benchmarks.jsonl` |

CLI: **`--print-llm-io`** (off by default).

## Input / output

**Input:** `documents.jsonl`, `benchmarks.jsonl`.

**Output:** `run-<timestamp>/` with cleaned/corpus/rejected JSONL, `run_summary.json`, `run.log`.

## Error handling

- Clean/quality parse failures are logged; docs may be skipped.
- Exit code 1 if no documents are kept.
