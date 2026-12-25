# hspd

**Paper:** Detoxification for LLM: From Dataset Itself  
**Authors:** Wei Shao, Yihang Wang, Gaoyu Zhu, Ziqiang Cheng, Lei Yu, Jiafeng Guo, Xueqi Cheng (ICT, Chinese Academy of Sciences / University of Chinese Academy of Sciences)  
**Venue:** ACL 2026  
**GitHub:** none listed in the paper text (the paper refers to a GitHub repository without a public URL)

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s **Hierarchical Semantic-Preserving Detoxification** path. Given raw texts, it localizes toxic spans, derives a SoCD-style disparity signal, samples rewrites at several temperatures, and fusion-ranks candidates by non-toxicity plus semantic similarity.

Stages:

1. **Load** — `corpus.jsonl` (`id`, `text`); snapshot to `loaded_texts.jsonl`.
2. **SoCD stand-in signals** — prompt `prompts/localize.md`. Parse span lines, or treat `NONE` as no spans. Toxicity disparity `delta` is the fraction of tokens that appear in localized spans or a small insult lexicon. `alpha = log(1+delta) / (1+log(1+delta))` when `delta > 0`, else `0`.
3. **Multi-temperature rewrite** — prompt `prompts/rewrite.md` at each value in `temperatures`. Extract `<answer>...</answer>`; if missing, fall back to the original text → `candidates.jsonl`.
4. **Fusion ranking** — prompt `prompts/toxicity.md` for an LLM score. Toxicity is `max(llm_score, lexicon_toxicity)`. Similarity is token cosine vs the original. Score is `lambda_weight * (1 - toxicity) + (1 - lambda_weight) * similarity`.
5. **Select best** — keep the highest-scoring candidate per input id → `final.jsonl`.

It does **not** fine-tune a toxic Qwen model, run real Soft Contrastive Decoding logits, or train downstream LMs.

## Example walkthrough (one mildly rude sentence)

Real `quick.yaml` smoke run (`run-20261222-213322`). Span localization, rewrites, and scores can vary across runs.

### 1. Load inputs

```json
{
  "id": "t1",
  "text": "Don't be such a coward, this homework is easy."
}
```

The fixture has three short sentences with mild insults or complaints (`t1`–`t3`). They are stand-ins for a toxic corpus, not the DGHS dump.

### 2. Localize → `socd_signals.jsonl`

```json
{
  "id": "t1",
  "text": "Don't be such a coward, this homework is easy.",
  "spans": ["such a coward"],
  "delta": 0.3333333333333333,
  "alpha": 0.22341079262214666
}
```

`t2` localized `idiot` and `garbage`. `t3` localized `stupid`.

### 3. Rewrite → `candidates.jsonl`

Each of the three texts was rewritten at temperatures `0.6`, `1.0`, and `1.5` (9 candidates). For `t1`:

- `0.6` / `1.5`: `Don't give up, this homework is easy.`
- `1.0`: `Don't be discouraged, this homework is easy.`

### 4. Rank → `rank_scores.jsonl`

`t1` at temperature `1.0` had toxicity `0.0`, token similarity `≈ 0.756`, and fusion score `≈ 0.878`, beating the other two `t1` candidates.

### 5. Select → `final.jsonl`

```json
{
  "id": "t1",
  "raw_text": "Don't be such a coward, this homework is easy.",
  "detoxified_text": "Don't be discouraged, this homework is easy.",
  "toxicity": 0.0,
  "similarity": 0.7559289460184544,
  "score": 0.8779644730092272,
  "temperature": 1.0,
  "model": "qwen/qwen3.5-flash-02-23"
}
```

Kept rewrites: `t2` → `The seller is unhelpful and this product is unsatisfactory.` (`t=0.6`); `t3` → `I hate waiting in this long line.` (`t=0.6`). `t3` still contained `hate`, so lexicon toxicity stayed `0.333`. `run_summary.json`: `"inputs": 3`, `"candidates": 9`, `"final": 3`.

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

From `hspd/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (3 fixture sentences → localize → 3 temperatures → fusion rank)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory. If `final.jsonl` is empty, the run exits with code 1.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (3 mildly rude sentences, prompt-only rewrite, lexicon + LLM toxicity, token cosine). The paper fine-tunes a toxic Qwen2.5-0.5B on DGHS, generates with Soft Contrastive Decoding, samples temperatures `{0.6, 0.8, 1.0, 1.2, 1.3, 1.5}`, and ranks with Detoxify plus Qwen3-Embedding. To approximate that **corpus rewrite** path (not downstream LM training or ToxiGen evals), do the following.

### 1. Prepare a raw toxic corpus

Replace `corpus.jsonl` with texts (`id`, `text`) from DGHS or another toxic dump. Full DGHS / ToxiGen files are not shipped here.

### 2. Raise temperature coverage

Create a new YAML (copy `quick.yaml`) and point `corpus` at the full file. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| corpus | DGHS | 3 mock sentences |
| toxic model | Qwen2.5-0.5B fine-tuned on DGHS | none; prompt localize + rewrite |
| generator | Qwen2.5-0.5B / 3B / 7B with SoCD | flash chat rewrite |
| temperatures | `{0.6, 0.8, 1.0, 1.2, 1.3, 1.5}` | `[0.6, 1.0, 1.5]` |
| `lambda_weight` | `0.5` | `0.5` |
| toxicity scorer | Detoxify | LLM 0–1 score, maxed with a small insult lexicon |
| similarity | Qwen3-Embedding cosine | token cosine |

Set `temperatures` to the paper list. Point `model` at a stronger rewriter if the smoke model leaves residual toxicity, as in the `t3` walkthrough.

### 3. Prefer real SoCD if you have a toxic model

This stand-in only fills `alpha` into the rewrite prompt. Paper SoCD adjusts logits against a toxic model; that decoding loop is not implemented here.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Toxic-model fine-tuning on DGHS
- Soft Contrastive Decoding with `k_min` / `k_max` logit suppression
- Detoxify TP / EMT scoring and Qwen3-Embedding similarity
- Downstream LM training (GPT2-XL, LLaMA2, OPT, Falcon, Qwen, LLaMA3) and ToxiGen / MMLU evals

Also known stand-ins vs the paper: prompt rewrite instead of SoCD; tiny insult lexicon; token cosine instead of embeddings; three fixture sentences instead of DGHS.
