# error_norm_truncation

**Paper:** Error Norm Truncation: Robust Training in the Presence of Data Noise for Text Generation Models  
**Authors:** Tianjian Li, Haoran Xu, Philipp Koehn, Daniel Khashabi, Kenton Murray  
**arXiv:** [https://arxiv.org/abs/2310.00840](https://arxiv.org/abs/2310.00840)  
**GitHub:** [https://github.com/tianjianl/error_norm_truncation](https://github.com/tianjianl/error_norm_truncation)

## Pipeline description

This project implements an **offline noisy-example filter** inspired by Error Norm Truncation. The paper scores each **token** during training with the L2 distance between the model’s predicted token distribution and the one-hot ground-truth token, then hard-prunes high error-norm tokens. This package instead asks an LLM to rate how noisy a `(context, target)` pair looks on a 0–1 scale, then **truncates** the highest-scoring fraction of examples.

Stages:

1. **Load inputs** — JSONL rows with `id`, `context`, `target`.
2. **LLM noise score** — prompt `prompts/noise.md` (`{context}`, `{target}`); parse `ERROR: <n>` (case-insensitive). If the reply does not match, use `0.5`. Write `scores.jsonl` with `error_norm`.
3. **Truncate** — sort by `error_norm` descending; drop `max(1, int(n * drop_ratio))` rows to `filtered.jsonl` (`decision: truncate`); write the rest to `kept.jsonl`.
4. **Summary** — `run_summary.json` with `docs`, `kept`, `dropped`.

It does **not** train a generator, compute token-level L2 error norms, or reproduce the paper’s MT / WikiText / summarization experiments.

## Example walkthrough (one fixture row)

Below is one real path from `quick.yaml` for fixture `e2` (wrong capital). LLM scores can vary across runs.

### 1. Load inputs

```json
{
  "id": "e2",
  "context": "The capital of France is",
  "target": "Berlin"
}
```

### 2. LLM noise score → `scores.jsonl`

The model is asked to reply `ERROR: <n>`. On this smoke run:

```json
{
  "id": "e2",
  "context": "The capital of France is",
  "target": "Berlin",
  "error_norm": 1.0
}
```

Correct completions (`e1`, `e3`, `e5`) scored `0.0`. The other noisy rows (`e4`, `e6`) scored `1.0`.

### 3. Truncate highest scores

With 6 fixture rows and `drop_ratio: 0.34`, `n_drop = max(1, int(6 * 0.34)) = 2`. The two highest `error_norm` rows go to `filtered.jsonl`. Ties keep original order among equal scores, so this run dropped `e2` and `e4`:

```json
{
  "id": "e2",
  "context": "The capital of France is",
  "target": "Berlin",
  "error_norm": 1.0,
  "decision": "truncate"
}
```

Kept rows in `kept.jsonl` keep the score fields and omit `decision`. On this run that included `e6` (`error_norm: 1.0`) because only two rows are dropped.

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

From `error_norm_truncation/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (6 context/target fixtures → LLM noise scores → drop top fraction)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (6 short context/target pairs, flash chat model, `drop_ratio: 0.34`). The paper’s ENT method is a **training-time** token truncation rule, not an LLM rater. To scale the **implemented** offline filter, do the following.

### 1. Prepare a full noisy generation table

Replace `documents.jsonl` with your `(context, target)` pairs (schema: `id`, `context`, `target`) — e.g. MT source/target, summarization article/summary, or LM prefixes. Paper corpora include opus-100, WikiText-103, and CNN/DailyMail; they are not shipped here.

### 2. Raise scoring knobs

Create a new YAML (copy `quick.yaml`) and point `documents` at the full file. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| data | opus-100 / WikiText-103 / CNN-DM | 6 mock pairs |
| quality score | token L2 error norm of the **training model** | LLM `ERROR:` rating |
| truncation | fraction or threshold **during** training iterations | offline `drop_ratio` |
| noise study | 10–50% untranslated / shuffled MT | mixed clean / wrong fixtures |
| `model` | fairseq Transformer / GPT-2-large / T5 / BART | `qwen/qwen3.5-flash-02-23` |
| `max_tokens` | n/a (no LLM rater) | `16` |

Raise `max_tokens` only if the rater needs more room to emit `ERROR: <n>`. Set `drop_ratio` to the fraction you want truncated.

### 3. Prefer a faithful ENT implementation for the paper method

For token-level error norms inside the training loop, use [tianjianl/error_norm_truncation](https://github.com/tianjianl/error_norm_truncation) (fairseq MT, language modeling, T5 summarization). This package only filters examples with an LLM score.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- In-training ENT / ENT-Fraction / ENT-Threshold objectives
- Token-level L2 error-norm computation from model logits
- Machine translation, WikiText-103 LM, and summarization training
- Synthetic noise injection (untranslated / misordered targets) and BLEU / PPL evals
- Loss Truncation and TaiLr baselines

Also known stand-ins vs the paper: LLM 0–1 noise ratings named `error_norm`; unparsed replies default to `0.5`; YAML `reasoning` is accepted by `common_lib.llm.chat` and discarded.
