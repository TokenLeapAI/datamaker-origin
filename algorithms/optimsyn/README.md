# OptimSyn (optimsyn)

Minimal quick-run reimplementation of the **data synthesis** pipeline from
[OptimSyn: Influence-Guided Rubrics Optimization for Synthetic Data Generation](https://arxiv.org/abs/2604.00536)
(Fan et al.), based on [FanZT6/OptimSyn](https://github.com/FanZT6/OptimSyn) `data_synthesis/`.

From seed documents + a tiny validation set, this project:

1. Generates seed-specific rubrics with an LLM
2. Synthesizes teacher QA under those rubrics
3. Applies validity checks + an influence-proxy refine loop
4. Emits synthetic QA JSONL

It does **not** run LoRA warmup, GRPO, or true influence gradients.


## Supported tasks

- Rubric-guided synthetic QA generation with influence-proxy refinement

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
| seeds | large domain set | tiny `documents.jsonl` |
| validation | held-out | tiny `validation.jsonl` |
| influence | gradient/influence scores | TF-IDF cosine proxy |
| `refine_rounds` | multi | 1 |
| `max_docs` | large | small |
| model | paper teacher | `qwen/qwen3.5-flash-02-23` |

CLI: **`--print-llm-io`** (off by default).

## Input / output

**Input:** `documents.jsonl`, `validation.jsonl`.

**Output:** `run-<timestamp>/` with `rubrics.jsonl`, `qa_output` / kept QA, `rejected.jsonl`, `run_summary.json`, `run.log`.

## Error handling

- Per-doc rubric/QA/refine failures are logged and skipped.
- Exit code 1 if no QA kept.
