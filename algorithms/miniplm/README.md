# miniplm

**Paper:** MiniPLM: Knowledge Distillation for Pre-training Language Models  
**Authors:** Yuxian Gu, Hao Zhou, Fandong Meng, Jie Zhou, Minlie Huang (Tsinghua CoAI / Tencent WeChat AI)  
**arXiv:** [https://arxiv.org/abs/2410.17215](https://arxiv.org/abs/2410.17215)  
**GitHub:** [https://github.com/thu-coai/MiniPLM](https://github.com/thu-coai/MiniPLM)

## Pipeline description

This project implements a **smoke-scale stand-in** of the paper’s **Difference Sampling** curation path. Given a pretraining document pool, it samples a reference subset, fits a whitespace unigram stand-in for the tiny reference LM, asks an LLM for a 1–100 teacher-quality score, maps that score to a log-prob proxy, drops rows with reward `< 0`, and keeps the top `sampling_ratio` of the remaining non-reference pool.

Stages:

1. **Load** — JSONL `id`, `text`; snapshot `loaded_docs.jsonl`.
2. **Reference subset** — sample `n_ref = max(1, int(n * ref_fraction))` ids (and not the whole pool when `n > 1`) with `seed`. Write `d_ref.jsonl`.
3. **Fit reference unigram** — token log-priors on `D_ref`; write `ref_priors.json` (`vocab_size` plus the top 40 non-unk tokens).
4. **Score** — unigram mean log-prob `log_p_ref`; LLM `SCORE: <n>` via `prompts/teacher_score.md`; `log_p_teacher = log(score/100 + 1e-6)`; `reward = log_p_teacher - log_p_ref`. Write `scores.jsonl`. Failed teacher parses set quality / reward to `null`.
5. **Difference sampling** — exclude `D_ref`; drop `reward < 0` or missing reward as noise; keep `k = max(1, int(n_eligible * sampling_ratio))` by reward. Write `kept.jsonl` / `filtered.jsonl`.

It does **not** pretrain Qwen teacher / reference / student LMs, run 50B-token KD experiments, or evaluate the nine downstream tasks.

## Example walkthrough (one document)

Below is one real path from `quick.yaml` for `d1`. Reference sampling is seeded (`seed: 42`); teacher scores can vary across runs.

### 1. Load inputs

```json
{
  "id": "d1",
  "text": "Transformer language models learn hierarchical syntax and long-range dependencies by attending over token sequences during pre-training on diverse web text."
}
```

The fixture has eight short documents (`d1`–`d8`), mixing clean LM prose with spam, repetition, and malformed fragments.

### 2. Reference subset → `d_ref.jsonl`

With `ref_fraction: 0.25`, `seed: 42`, and 8 docs, `|D_ref| = 2`. This run sampled `d1` and `d2`.

### 3. Unigram fit → `ref_priors.json`

```json
{
  "vocab_size": 34,
  "top": [["transformer", -3.4965075614664802]]
}
```

### 4. Score → `scores.jsonl`

```json
{
  "id": "d1",
  "text": "Transformer language models learn hierarchical syntax and long-range dependencies by attending over token sequences during pre-training on diverse web text.",
  "in_d_ref": true,
  "teacher_quality": 95.0,
  "log_p_teacher": -0.05129224175652562,
  "log_p_ref": -3.4965075614664807,
  "reward": 3.445215319709955,
  "raw_teacher": "SCORE: 95"
}
```

### 5. Difference sampling → `kept.jsonl` / `filtered.jsonl`

`d1` is excluded because it is in `D_ref`. This run kept `d3`, `d5`, and `d7`. Kept rows copy the score fields and add `"decision": "keep"`. Filtered rows use `decision` in `{d_ref_excluded, noise_filter, below_topk}`.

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

From `miniplm/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (8 fixture docs → 2-doc D_ref → teacher proxy scores → keep 50% of eligible non-ref pool)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (8 mock docs, `ref_fraction: 0.25`, `sampling_ratio: 0.5`, flash chat score proxy). The paper trains a tiny reference LM on `D_ref`, scores the remaining corpus with a Qwen-family teacher, keeps the top-`α` by `log p - log p_ref` (main experiments use `α = 0.5`), and pretrains student LMs on the refined corpus. To approximate that **curation** path (not student pretraining), do the following.

### 1. Prepare a full pretraining dump

Replace `documents.jsonl` with tokenized-or-raw pretraining rows (schema: `id`, `text`). The paper’s large corpus is not shipped here.

### 2. Align sampling knobs

Create a new YAML (copy `quick.yaml`) and point `documents` at the full JSONL.

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| teacher | Qwen-1.5 sequence log-likelihood | flash chat `SCORE: 1–100` mapped to `log(score/100)` |
| reference LM | tiny LM trained on `D_ref` | whitespace unigram on `D_ref` |
| `sampling_ratio` (`α`) | `0.5` in main runs (ablations `0.3`–`0.9`) | `0.5` |
| `D_ref` | small uniform subset | `ref_fraction: 0.25` |
| generator | offline teacher inference | `qwen/qwen3.5-flash-02-23` |

Lower `sampling_ratio` if you want a smaller, harder slice. Point `model` at a strong OpenAI-compatible endpoint.

### 3. Prefer strong text endpoints

Point `OPENAI_BASE_URL` / `model` at OpenRouter or a local vLLM OpenAI-compatible server. This smoke runner scores documents sequentially.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Training the reference LM and Qwen / Llama / Mamba students
- Token-level teacher and reference log-likelihoods
- MiniPLM-proxy regression of reward onto a small model
- 50B-token pretraining, nine-task evals, and scaling-curve fits

Also known stand-ins vs the paper: flash quality scores instead of teacher log-probs; unigram `p_ref` instead of a trained tiny LM; `D_ref` excluded from the kept training slice.
