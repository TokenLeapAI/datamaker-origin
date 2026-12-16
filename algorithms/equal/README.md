# EQUAL (equal)

Minimal quick-run reimplementation of the **data curation / synthesis** pipeline from
[Not All Documents Are What You Need for Extracting Instruction Tuning Data](https://arxiv.org/abs/2505.12250)
(Zhang et al.). Anonymous code was unavailable; implemented from the paper (Algorithm 1 + Appendix-style prompts).

From tiny candidate documents + a reference QA set, this project:

1. Warm-up extracts on a few docs (embedding alignment stand-in)
2. Clusters documents
3. Selects clusters via MAB DS-scores with an OT-vs-reference reward stand-in
4. Extracts + refines instruction QA pairs via OpenRouter
5. Emits instruction QA JSONL until a pair budget is met

It does **not** train LLMs or fine-tune BGE embeddings.


## Supported tasks

- Document → instruction-tuning QA extraction with cluster/MAB selection aligned to a reference set

## Prerequisites

- Python 3.10+
- An [OpenRouter](https://openrouter.ai/) API key (read by `OpenAI-compatible client (`OPENAI_API_KEY`, default OpenRouter base URL)`)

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

All settings live in `io_data/config/quick.yaml`. See [data_docs/config_doc.md](data_docs/config_doc.md).

| Key | Paper / source | Quick |
|-----|----------------|-------|
| document pool | AutoMathText / StackOverflow scale | tiny `documents.jsonl` |
| reference set | curated QA | tiny `reference.jsonl` |
| embedding | fine-tuned BGE | TF-IDF / bag stand-in |
| OT | Sinkhorn | greedy cosine OT stand-in |
| `max_pairs` | large γ budget | small (e.g. 6) |
| `n_clusters` | many | small |
| model | paper LLM | `qwen/qwen3.5-flash-02-23` |
| workers | multi | 1 |

CLI flags:

- **`--print-llm-io`** — dump full LLM I/O (**off by default**)

## Input / output

**Input:** `documents.jsonl` (`id`, `text`) and `reference.jsonl` (reference QA pairs).

**Output:** `io_data/output_data/run-<timestamp>/` with `qa_pairs.jsonl`, `rejected.jsonl`, intermediates (`loaded_*.jsonl`, `warmup_raw.jsonl`, `clusters.json`, `mab_pulls.jsonl`, `extract_raw.jsonl`), `run_summary.json`, `run.log`.

## Error handling

- Per-doc extract/refine failures are logged and skipped.
- Exit code 1 if no QA pairs are kept.
