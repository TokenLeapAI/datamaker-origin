# adadpsyn

**Paper:** Data-adaptive Differentially Private Prompt Synthesis for In-Context Learning  
**Authors:** Fengyu Gao, Ruida Zhou, Tianhao Wang, Cong Shen, Jing Yang (University of Virginia / UCLA)  
**arXiv:** [https://arxiv.org/abs/2410.12085](https://arxiv.org/abs/2410.12085)  
**GitHub:** [https://github.com/gfengyu/AdaDPSyn](https://github.com/gfengyu/AdaDPSyn)

## Pipeline description

This project implements a **smoke-scale stand-in** of the paper’s **AdaDPSyn** recipe: privately summarize a labeled corpus, pick a target class from a noisy center, then ask an LLM to emit synthetic few-shot demonstrations for in-context learning.

Stages:

1. **Load private docs** — JSONL rows with `id`, `text`, `label`; snapshot to `private.jsonl`.
2. **Subset votes + noisy mean + radius** — sample `n_subsets` subsets of size `subset_size`; map each label to a 1-D index; record subset means; add Gaussian noise (`noise_sigma`); iteratively shrink a covering radius (`lib/dp.py`). Pick the label whose index is closest to the noisy center.
3. **LLM demo synthesis** — prompt `prompts/synth_example.md` with the target label and private exemplars of that label; parse JSON `{text, label}` (fallback: first line of the raw reply). Write `n_synthetic` rows.
4. **ICL export** — concatenate kept demos into `icl_prompt.txt` as `Text:` / `Label:` pairs.

It does **not** compute LLM next-token probability vectors, solve DP 1-clustering on embeddings, or reproduce the paper’s AGNews / DBPedia / MIT ICL evals.

## Example walkthrough (one private doc + DP stage)

Below is the real `quick.yaml` fixture plus the **deterministic** Stage 2 numbers from a seeded replay (`seed: 42`), then one recorded Stage 3 synthesis. LLM text can vary across runs.

### 1. Load inputs

```json
{
  "id": "e1",
  "text": "Stocks rallied as inflation cooled.",
  "label": "business"
}
```

The fixture has six rows: two `business`, two `sports`, two `tech`.

### 2. Subset votes → `subsets.jsonl` / `dp_stats.json`

With `n_subsets: 3`, `subset_size: 2`, labels indexed `business=0`, `sports=1`, `tech=2`:

```json
{"subset": 0, "ids": ["e6", "e1"], "mean": 1.0}
{"subset": 1, "ids": ["e1", "e3"], "mean": 1.0}
{"subset": 2, "ids": ["e2", "e6"], "mean": 1.5}
```

```json
{
  "center": 1.9602320078706994,
  "radius": 0.8978169273591039,
  "covered": [1.5],
  "labels": ["business", "sports", "tech"]
}
```

Target label for this seed is `tech` (index 2 is closest to the noisy center).

### 3. LLM synthesis → `kept.jsonl`

```json
{
  "id": "s1",
  "text": "A new AI chip reduces inference latency.",
  "label": "tech"
}
```

`icl_prompt.txt` then lists each kept row as `Text: …` / `Label: …`. On this smoke run the three kept texts were `A new AI chip reduces inference latency.`, `[tech] Quantum processor achieves new stability milestone.`, and `[tech] Quantum computing breakthrough achieved.`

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

From `adadpsyn/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (6 labeled fixtures → noisy center → 3 synthetic demos)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (6 short labeled headlines, `n_synthetic: 3`, flash chat model). The paper generates differentially private few-shot ICL demonstrations from a full private classification / IE corpus. To approximate that **data-generation** path (not ICL accuracy evals), do the following.

### 1. Prepare a full private labeled corpus

Replace `documents.jsonl` with the private task set (schema: `id`, `text`, `label`). Point `documents` in a new YAML at that JSONL.

### 2. Raise DP / generation knobs

Create a new YAML (copy `quick.yaml`) and scale:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| private corpus | AGNews / DBPedia / TREC / MIT-G / MIT-D | 6 mock headlines |
| aggregation | next-token probability vectors + DP 1-clustering | 1-D label-index means |
| `n_shots` / `n_synthetic` | default 4-shot ICL | `3` |
| `n_subsets` / `subset_size` | paper \(M\), \(N\) (Tang et al. guidance) | `3` / `2` |
| noise / privacy | \((\varepsilon,\delta)\)-DP calibration | `noise_sigma: 0.5` |
| generator | Llama-2-7b-hf (vLLM) / GPT-4o mini in evals | `qwen/qwen3.5-flash-02-23` |
| `max_tokens` | demo-length generations | `128` |

Raise `n_synthetic`, `n_subsets`, `subset_size`, and `max_tokens`; point `model` at a strong OpenAI-compatible endpoint.

### 3. Prefer a strong text endpoint

Point `OPENAI_BASE_URL` / `model` at OpenRouter or a local vLLM OpenAI-compatible server.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Full AdaDPSyn Algorithm 1 on LLM probability vectors, GoodRadius / DP projected mean, and formal \((\varepsilon,\delta)\) accounting
- ICL inference and accuracy tables (AGNews, DBPedia, TREC, MIT-G, MIT-D)
- Membership-inference / privacy-leakage experiments
- Official AdaDPSyn experiment scripts and dataset downloads from the upstream repo

Also known stand-ins vs the paper: label-index 1-D scores instead of clustered probability vectors; flash chat generation instead of the paper’s Llama-2 / GPT-4o-mini setups.
