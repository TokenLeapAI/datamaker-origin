# Swallow rewrite (`swallow_rewrite`)

Minimal quick-run of the **transform-and-retain** rewriting pipelines from
[Rewriting Pre-Training Data Boosts LLM Performance in Math and Code](https://arxiv.org/abs/2505.02881)
(Fujii et al.), based on [rioyokotalab/swallow-code-math](https://github.com/rioyokotalab/swallow-code-math).

**SwallowCode path:** syntax filter → style score stand-in → SGCR → SCOR → decontam  
**SwallowMath path:** boilerplate/context rewrite → decontam

It does **not** process Stack-v2 / FineMath-4+ at scale, run local Llama-3.3-70B, or continual-pretrain models.


## Supported tasks

- Rewrite noisy Python snippets into style-compliant, self-contained educational code
- Rewrite noisy math web text into clean step-by-step solutions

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

| Key | Paper / upstream | Quick |
|-----|------------------|-------|
| code input | The-Stack-v2 Python | tiny `code_docs.jsonl` |
| math input | FineMath-4+ | tiny `math_docs.jsonl` |
| pylint ≥7.0 | required | heuristic score; `use_pylint: false` |
| rewriter | Llama-3.3-70B-Instruct | OpenRouter flash |
| decontam | Jaccard ≥0.8 vs eval | tiny `decontam_refs.jsonl` |

CLI: **`--print-llm-io`** (off by default).

## Input / output

**Input:** `code_docs.jsonl`, `math_docs.jsonl`, `decontam_refs.jsonl`.

**Output:** `run-<timestamp>/` with `filtered.jsonl`, `sgcr.jsonl`, `scor.jsonl`, `math_rewritten.jsonl`, `kept.jsonl`, `run_summary.json`, `run.log`.

## Error handling

- Syntax-invalid code is filtered; SGCR/SCOR/math failures are logged and skipped.
- Exit code 1 if nothing is kept.
