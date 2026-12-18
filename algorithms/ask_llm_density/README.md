# Ask-LLM + Density (`ask_llm_density`)

Minimal quick-run of data-efficient pretraining curation from
[How to Train Data-Efficient LLMs](https://arxiv.org/abs/2402.09668)
(Sachdeva et al.). Ask-LLM prompt matches the paper / [nano-askllm](https://github.com/susumuota/nano-askllm).

From tiny documents, this project:

1. Scores each doc with Ask-LLM (informative yes/no)
2. Keeps top-`askllm_keep_ratio` by score
3. Estimates local density in a bag-of-words embedding space
4. IPS-samples ~`density_keep_ratio` (inverse density) for coverage

It does **not** train T5, run Flan-T5 logit scoring, or download Sentence-T5 / LSH stacks.


## Supported tasks

- Quality sampling (Ask-LLM) and coverage sampling (Density) for data-efficient pretraining

## Prerequisites

- Python 3.10+
- OpenRouter API key via `OpenAI-compatible client (`OPENAI_API_KEY`, default OpenRouter base URL)` (Ask-LLM stage)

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
| Ask-LLM scorer | Flan-T5 P(yes) | OpenRouter yes/no parse |
| Density embeddings | Sentence-T5 + LSH kernel | TF bag-of-words + RBF |
| keep rates | 10–80% studied | `askllm_keep_ratio` / `density_keep_ratio` 0.5 |
| model | Flan-T5-* | `qwen/qwen3.5-flash-02-23` |

CLI: **`--print-llm-io`** (off by default).

## Input / output

**Input:** `documents.jsonl` (`id`, `text`).

**Output:** `run-<timestamp>/` with `scores.jsonl`, `askllm_kept.jsonl`, `density_kept.jsonl`, `run_summary.json`, `run.log`.

## Error handling

- Ask-LLM failures score as 0 and continue.
- Exit code 1 if either kept set is empty.
