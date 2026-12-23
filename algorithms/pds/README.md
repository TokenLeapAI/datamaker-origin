# pds

**Paper:** Data Selection via Optimal Control for Language Models  
**Authors:** Yuxian Gu, Li Dong, Hongning Wang, Yaru Hao, Qingxiu Dong, Furu Wei, Minlie Huang  
**arXiv:** [https://arxiv.org/abs/2410.07064](https://arxiv.org/abs/2410.07064)  
**GitHub:** [https://github.com/microsoft/LMOps/tree/main/data_selection](https://github.com/microsoft/LMOps/tree/main/data_selection)

## Pipeline description

This project implements a **stand-in** for **PDS** (PMP-based Data Selection). Given a pretraining corpus and a short downstream guide, it samples a proxy subset, asks an LLM to score those docs against the guide (stand-in for PMP-Solver quality scores), fits a bag-of-words ridge scorer, infers scores on the full corpus, and keeps a Gumbel-Top-K subset.

Stages:

1. **Load** — pretraining docs (`id`, `text`) and downstream guides (`id`, `text`).
2. **Proxy sample** — uniformly sample `max(2, int(n * proxy_fraction))` docs with `seed`.
3. **Proxy scores** — LLM scores each proxy doc with `prompts/proxy_score.md` (`SCORE: <1-100>`). Need at least two parseable scores.
4. **Fit BoW scorer + infer** — ridge on proxy token frequencies; predict a score for every corpus doc.
5. **Gumbel-Top-K** — keep `max(1, int(n * selection_ratio))` docs after adding Gumbel noise scaled by `gumbel_tau`.

It does **not** train a proxy LM, run Algorithm 1 / PMP-Solver, fine-tune a 125M Fairseq-Dense scorer, or select 50B tokens from a 125B Common Crawl pool.

## Example walkthrough (one corpus doc)

Below is the real fixture record for corpus doc `d1`. Proxy sampling is seeded; LLM scores and the later ridge / Gumbel keep set can vary across runs.

### 1. Load inputs

```json
{"id": "d1", "text": "Transformer attention enables modeling long-range dependencies in natural language sequences for pre-training."}
```

Downstream guides used in the proxy prompt:

```json
{"id": "g1", "text": "Solve multi-step math word problems with clear reasoning."}
{"id": "g2", "text": "Answer factual science questions based on short passages."}
```

### 2. Proxy sample → `proxy.jsonl`

`proxy_fraction: 0.5` on 8 docs samples 4 proxy rows (`id`, `text`).

### 3. Proxy scores → `proxy_scores.jsonl`

On this smoke run `d1` was in the proxy sample:

```json
{
  "id": "d1",
  "text": "Transformer attention enables modeling long-range dependencies in natural language sequences for pre-training.",
  "gamma_proxy": 15.0,
  "raw": "SCORE: 15"
}
```

The other proxy rows scored `d2=0`, `d6=0`, and `d3=45`.

### 4. Inferred scores → `scores.jsonl`

```json
{
  "id": "d1",
  "text": "Transformer attention enables modeling long-range dependencies in natural language sequences for pre-training.",
  "score": 15.522882035664573
}
```

The fitted scorer is written to `scorer.json` as `{"vocab": [...], "weights": [...]}`.

### 5. Gumbel-Top-K → `kept.jsonl` / `filtered.jsonl`

`selection_ratio: 0.5` keeps 4 of 8 docs. This run kept `d3`, `d4`, `d5`, and `d8`:

```json
{
  "id": "d3",
  "text": "Instruction following requires clear procedural language and step-wise reasoning examples aligned with user goals.",
  "score": 41.6305921359271,
  "decision": "keep"
}
```

Filtered rows use `"decision": "filter"`. `d1` was filtered on this run after Gumbel noise.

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

From `pds/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (8 corpus docs, 2 guides → proxy LLM scores → BoW scorer → Gumbel-Top-K)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (8 mock docs, 2 guide sentences, LLM score stand-in, BoW ridge). The paper samples ~160K proxy instances, fits a 125M scorer, and selects 50B tokens from a 125B-token Common Crawl split. To approximate that **data-selection** pipeline (not LM pretraining), do the following.

### 1. Prepare corpus and downstream guides

Replace `documents.jsonl` with the target pretraining corpus (`id`, `text`). Replace `downstream.jsonl` with the downstream guide set (paper uses LIMA train pairs as the downstream loss).

### 2. Raise selection knobs

Create a new YAML (copy `quick.yaml`). Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| corpus | RedPajama Common Crawl, 125B tokens | 8 mock docs |
| proxy size | 160K uniformly sampled instances | `proxy_fraction: 0.5` (4 docs) |
| quality scores | PMP-Solver on a 160M proxy LM | LLM `SCORE: 1-100` |
| data scorer | 125M Fairseq-Dense + linear head | bag-of-words ridge (`max_vocab=200`) |
| `selection_ratio` | `r = 0.4` | `0.5` |
| `gumbel_tau` | paper \(\tau\) exploration; main run \(\delta=0.1\) | `0.1` |
| generator | n/a (proxy training) | `qwen/qwen3.5-flash-02-23` |

Raise corpus size and `proxy_fraction` so at least two proxy scores parse. Keep `gumbel_tau` near `0.1` unless you want harder Top-K.

### 3. Prefer strong text endpoints

Point `OPENAI_BASE_URL` / `model` at OpenRouter or a local vLLM OpenAI-compatible server for the proxy-score stage.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Proxy LM pretraining and PMP-Solver Algorithm 1
- 125M data-scorer fine-tuning
- 160M–1.7B pretraining and OLMo / MMLU evals
- Full 125B-token Common Crawl selection

Also known stand-ins vs the paper: chat LLM scores instead of PMP quality scores; bag-of-words ridge instead of a neural data scorer.
