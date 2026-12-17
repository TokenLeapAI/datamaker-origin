# Deep Ignorance filtering (deep_ignorance)

Minimal quick-run of the **data filtering / curation** pipeline from
[Deep Ignorance: Filtering Pretraining Data Builds Tamper-Resistant Safeguards into Open-Weight LLMs](https://arxiv.org/abs/2508.06601)
(O'Brien et al.), based on [EleutherAI/deep-ignorance](https://github.com/EleutherAI/deep-ignorance).

From a tiny document fixture + keyword blocklist, this project:

1. Escalates docs with ≥`keyword_count_threshold` blocklist hits
2. Classifies escalated docs with an LLM stand-in for ModernBERT
3. Emits kept / filtered corpora + judgments

It does **not** train models or run WMDP attacks. Fixtures use invented `proxy_*` keywords only.


## Supported tasks

- Two-stage pretraining-data safety filter (blocklist escalate → classifier)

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
| blocklist | curated dual-use terms | tiny `blocklist.csv` with `proxy_*` |
| escalate rule | ≥2 keyword hits | `keyword_count_threshold: 2` |
| classifier | ModernBERT | OpenRouter LLM JSON judge |
| model | — | `qwen/qwen3.5-flash-02-23` |

CLI: **`--print-llm-io`** (off by default).

## Input / output

**Input:** `documents.jsonl`, `blocklist.csv`.

**Output:** `run-<timestamp>/` with `kept.jsonl`, `filtered.jsonl`, `judgments.jsonl`, `run_summary.json`, `run.log`.

## Error handling

- Classifier failures fail-closed (treat as filter), matching upstream BERT error caution.
- Exit code 1 if configuration/input is invalid; successful runs may keep a subset.
