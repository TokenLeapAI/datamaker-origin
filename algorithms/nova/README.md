# nova

**Paper:** Aligning Large Language Models to Follow Instructions and Hallucinate Less via Effective Data Filtering  
**Authors:** Shuzheng Si, Haozhe Zhao, Gang Chen, Cheng Gao, Yuzhuo Bai, Zhitong Wang, Kaikai An, Kangyang Luo, Chen Qian, Fanchao Qi, Baobao Chang, Maosong Sun (Tsinghua University / Peking University / DeepLang AI)  
**Venue:** ACL 2025  
**GitHub:** [https://github.com/S1s-Z/NOVA](https://github.com/S1s-Z/NOVA)

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s NOVA instruction-filtering path. Given Alpaca-style instruction rows, it samples multiple model responses, estimates Internal Consistency Probing (ICP) and Semantic Equivalence Identification (SEI) familiarity, scores quality, mixes the two ranks, and keeps the top `keep_ratio`.

Stages:

1. **Load inputs** — `alpaca.jsonl` (`id`, `instruction`, `input`, `output`).
2. **Multi-sample generation** — few-shot prompt from `prompts/fs_prompt.txt`. Use `prompts/generate.txt` when `input` is non-empty, else `prompts/generate_no_input.txt`. Draw `sampling_num` responses per row.
3. **ICP** — hashed 32-d token embeddings, covariance, and mean log-eigenvalue consistency (`icp_alpha`). Fewer than two responses returns `1.0`.
4. **SEI** — cluster sampled responses with Jaccard `≥ sei_jaccard`, or when the shorter token set is a subset of the longer one. `semantic_score` is the winning matched cluster’s share of samples, or `0.001` if none match the gold `output`.
5. **Familiarity rank** — hashed-embedding `ConScore` is typically negative, so inconsistency is `exp(ConScore)` when `ConScore < 0`, else `max(ConScore, 1e-3)`. Familiarity is `semantic_score / inconsistency`. Sort descending.
6. **Quality rank** — prompt `prompts/quality.txt` at temperature `0`. Parse `Quality: N` and clip to `[0, 5]`; default `2.5` if unparsed. Sort by quality, then familiarity.
7. **Mixed rank and keep** — `order_index` is the mean of familiarity rank and quality rank. Keep `ceil(n * keep_ratio)` rows (at least 1) → `final.jsonl`.

It does **not** extract last-layer hidden states, run DeBERTa NLI, train a reward model, or fine-tune LLaMA.

## Example walkthrough (row `a2`)

Real `quick.yaml` smoke run (`run-20261224-134908`). Samples and ranks can vary across runs.

### 1. Load inputs

The fixture has five Alpaca-style rows, including one fictional Mars chess item (`a4`).

```json
{
  "id": "a2",
  "instruction": "Add the two numbers.",
  "input": "17 and 25",
  "output": "42"
}
```

### 2–5. Samples, ICP, SEI, familiarity

On this run, `a2` produced `["42", "42"]`. Both samples matched the gold output, so `semantic_score` was `1.0`. Familiarity ranked `a2` and `a5` first. `a4` clustered into two groups, matched neither sample to the gold answer, and ranked last (`familiarity ≈ 0.50`, quality `0`).

### 6–7. Quality, mixed rank, keep → `final.jsonl`

`keep_ratio: 0.4` keeps `ceil(5 * 0.4) = 2` rows: `a2` and `a5`.

```json
{
  "id": "a2",
  "instruction": "Add the two numbers.",
  "input": "17 and 25",
  "output": "42",
  "familiarity": 999.9999999999998,
  "quality": 5.0,
  "familiarity_rank": 1,
  "quality_rank": 1,
  "order_index": 1.0
}
```

`run_summary.json`: `"rows": 5`, `"sampling_num": 2`, `"keep_ratio": 0.4`, `"final": 2`, `"kept_ids": ["a2", "a5"]`.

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

From `nova/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (5 instruction rows → 2 samples each → mixed rank keep)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (5 mock rows, `sampling_num: 2`, `keep_ratio: 0.4`, flash chat generator / quality judge). The paper samples more responses and keeps a small familiar subset of Alpaca-scale data. To approximate that **filtering** path (not SFT), do the following.

### 1. Prepare instruction data

Replace `alpaca.jsonl` with instruction rows (`id`, `instruction`, `input`, `output`). Full Alpaca / Alpaca-GPT4 dumps are not shipped here.

### 2. Raise sampling and keep knobs

Create a new YAML (copy `quick.yaml`) and point `data` at the full file. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| data | Alpaca / Alpaca-GPT4 | 5 mock rows |
| `sampling_num` | typically 10 | `2` |
| ICP | last-token last-layer embeddings | hashed 32-d token counts |
| SEI | DeBERTa-large-mnli | Jaccard / token-subset match |
| quality | expert-aligned reward model | LLM `Quality: N` judge |
| keep | e.g. top 5% | `keep_ratio: 0.4` |
| generator | target SFT model | `qwen/qwen3.5-flash-02-23` |

Raise `sampling_num` and lower `keep_ratio`. Point `model` at the model you plan to fine-tune, because familiarity is measured from that model’s samples.

### 3. Prefer hidden-state ICP and NLI SEI

This stand-in never reads model hidden states or an NLI checkpoint.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Internal-state extraction
- DeBERTa NLI clustering
- Reward-model training on expert preferences
- Instruction tuning and hallucination evals

Also known stand-ins vs the paper: hashed embeddings for ICP; lexical SEI; LLM quality scores; smoke keep ratio of 40%.
