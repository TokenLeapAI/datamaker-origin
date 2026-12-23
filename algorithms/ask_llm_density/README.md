# ask_llm_density

**Paper:** How to Train Data-Efficient LLMs  
**Authors:** Noveen Sachdeva, Benjamin Coleman, Wang-Cheng Kang, Jianmo Ni, Lichan Hong, Ed H. Chi, James Caverlee, Julian McAuley, Derek Zhiyuan Cheng (Google DeepMind / Texas A&M / UC San Diego)  
**arXiv:** [https://arxiv.org/abs/2402.09668](https://arxiv.org/abs/2402.09668)  
**GitHub:** none (Ask-LLM prompt matches the paper and [nano-askllm](https://github.com/susumuota/nano-askllm); this project is built from the paper)

## Pipeline description

This project implements a **smoke-scale stand-in** of the paper’s **Ask-LLM** quality sampling and **Density** coverage sampling. Given pretraining documents, an LLM scores each row as informative yes/no; the pipeline keeps the top `askllm_keep_ratio` by that score, then independently estimates bag-of-words density and inverse-density samples about `density_keep_ratio` of the full pool.

Stages:

1. **Load documents** — JSONL with `id`, `text`.
2. **Ask-LLM scoring** — fill `prompts/ask_llm.md` and parse a yes/no reply into `askllm_score` (1.0 / 0.0 / 0.7 / 0.3). Failures score `0` and continue. Write `scores.jsonl`.
3. **Ask-LLM keep** — keep `k = max(1, round(n * askllm_keep_ratio))` docs with the highest `askllm_score`. Write `askllm_kept.jsonl`.
4. **Density scoring** — TF bag-of-words embeddings (vocab cap 500), RBF kernel with `density_bandwidth`, density = sum of kernel values to other docs. Append density rows to `scores.jsonl`.
5. **Density IPS sample** — sample `max(1, round(n * density_keep_ratio))` ids without replacement, proportional to inverse density (`random.Random(0)`). Write `density_kept.jsonl`.

Ask-LLM keep and Density keep are **independent** subsets of the same input pool. It does **not** train T5, score Flan-T5 `P(yes)` logits, embed with Sentence-T5, run LSH kernels, or download C4.

## Example walkthrough (one document)

Below is one real path from `quick.yaml` for `good_wiki`. Ask-LLM labels can vary across runs; density scores are deterministic for a given fixture.

### 1. Load inputs

```json
{
  "id": "good_wiki",
  "text": "The mitochondrion is a double-membrane-bound organelle found in most eukaryotic organisms. Mitochondria generate most of the cell's supply of adenosine triphosphate (ATP), used as a source of chemical energy."
}
```

The fixture has eight short documents (`good_wiki`, `good_news`, `niche_ok`, `no_context_q`, `nonsense_repeat`, `spam`, `dup_a`, `dup_b`).

### 2. Ask-LLM → `scores.jsonl`

```json
{
  "id": "good_wiki",
  "askllm_score": 1.0,
  "raw": "yes"
}
```

`raw` is truncated to 200 characters. After parsing, the first token `yes` / `no` maps to `1.0` / `0.0`; mixed replies map to `0.7` if `yes` appears, else `0.3`.

### 3. Ask-LLM keep → `askllm_kept.jsonl`

With `askllm_keep_ratio: 0.5` and 8 docs, `k = 4`:

```json
{
  "id": "good_wiki",
  "text": "The mitochondrion is a double-membrane-bound organelle found in most eukaryotic organisms. Mitochondria generate most of the cell's supply of adenosine triphosphate (ATP), used as a source of chemical energy.",
  "askllm_score": 1.0
}
```

### 4–5. Density → `scores.jsonl` then `density_kept.jsonl`

```json
{
  "id": "good_wiki",
  "density": 0.2808880070275963
}
```

```json
{
  "id": "good_wiki",
  "text": "The mitochondrion is a double-membrane-bound organelle found in most eukaryotic organisms. Mitochondria generate most of the cell's supply of adenosine triphosphate (ATP), used as a source of chemical energy.",
  "density": 0.2808880070275963
}
```

`density` is the RBF sum over the other documents. Inverse-density sampling prefers low-density rows.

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

From `ask_llm_density/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (8 fixture docs → Ask-LLM keep 50% + Density IPS keep 50%)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (8 mock docs, keep ratios `0.5`, flash chat yes/no parse). The paper scores C4 with Flan-T5 `{Small…XXL}` Ask-LLM and Sentence-T5-Base Density, studying keep rates from about 10–80% (and Ask-LLM still strong after rejecting up to 90%). To approximate that **curation** path (not T5 pretraining), do the following.

### 1. Prepare a full candidate corpus

Replace `documents.jsonl` with C4-style pretraining rows (schema: `id`, `text`). Full C4 is not shipped here.

### 2. Align keep ratios and the scorer

Create a new YAML (copy `quick.yaml`) and point `documents` at the full JSONL.

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| corpus | C4 | 8 mock docs |
| Ask-LLM scorer | Flan-T5 `P(yes)` | OpenRouter yes/no parse |
| Density embeddings | Sentence-T5-Base (+ kernel / LSH at scale) | TF bag-of-words + RBF |
| keep rates | 10–80% studied | `askllm_keep_ratio` / `density_keep_ratio` `0.5` |
| model | Flan-T5-* | `qwen/qwen3.5-flash-02-23` |

Raise keep counts by lowering the two ratios only if you want a larger retained slice. Point `model` at a strong instruction-tuned OpenAI-compatible endpoint.

### 3. Prefer strong text endpoints

Point `OPENAI_BASE_URL` / `model` at OpenRouter or a local vLLM OpenAI-compatible server. This smoke runner scores documents sequentially (no `workers` key).

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- T5-Small / T5-Large pretraining and GLUE / SuperGLUE / perplexity evals
- Flan-T5 logit scoring of the token `yes`
- Sentence-T5 embeddings, LSH, and the 19-sampler comparison
- Full C4 download and 184B-token training runs

Also known stand-ins vs the paper: flash chat yes/no parse instead of Flan-T5 `P(yes)`; TF bag-of-words + RBF instead of Sentence-T5; Ask-LLM and Density written as separate kept sets rather than a combined training mix.
