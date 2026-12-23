# mind

**Paper:** MIND: Math Informed syNthetic Dialogues for Pretraining LLMs  
**Authors:** Syeda Nahida Akter, Shrimai Prabhumoye, John Kamalu, Sanjeev Satheesh, Eric Nyberg, Mostofa Patwary, Mohammad Shoeybi, Bryan Catanzaro  
**arXiv:** [https://arxiv.org/abs/2410.12881](https://arxiv.org/abs/2410.12881)  
**GitHub:** none (paper + HuggingFace dataset `nvidia/Nemotron-MIND`; no official generation repo)

## Pipeline description

This project implements a **MIND** stand-in for math-informed synthetic dialogues. Given short math passages, it generates conversations in configured styles, drops generations below a word-count floor, and writes a blend listing of kept synthetics plus raw seeds.

Stages:

1. **Load inputs** — seed docs (`id`, `text`); snapshot to `loaded.jsonl`.
2. **Generate dialogues** — for each seed and each name in `styles`, fill `prompts/<style>.md` and generate a conversation. Each row is `{id, seed_id, style, text, n_words}` in `dialogues_raw.jsonl`. Keep if `n_words >= min_words`; otherwise append to `filtered.jsonl`.
3. **Blend listing** — write `blend_listing.jsonl` with `{"type":"synthetic","id":...}` for kept dialogues and `{"type":"raw","id":...}` for each seed.

It does **not** download OpenWebMath, run the paper’s seven conversational styles, apply the paper’s 50-token heuristic on 500-token chunks, mix CommonCrawl, or continued-pretrain a 7B model.

## Example walkthrough (one math passage)

Below is one real path from `quick.yaml` for seed `m1`. LLM dialogue text can vary across runs.

### 1. Load inputs

```json
{
  "id": "m1",
  "text": "The quadratic formula solves ax^2+bx+c=0 as x=(-b±sqrt(b^2-4ac))/(2a). The discriminant D=b^2-4ac determines the number of real roots."
}
```

### 2. Generate dialogues → `dialogues_raw.jsonl` / `kept.jsonl` / `filtered.jsonl`

With `styles: [layman_knowall, two_students, professor_student]`, seed `m1` yields three rows such as:

```json
{
  "id": "m1_layman_knowall",
  "seed_id": "m1",
  "style": "layman_knowall",
  "text": "\"Excuse me,\" said the curious layman, \"I see this quadratic formula, but why does that part under the square root matter so much?\"\n\nThe expert smiled. \"That's the discriminant, $D = b^2 - 4ac$. Let's break it down step-by-step. The formula finds where a parabola crosses the x-axis.\" ...",
  "n_words": 215
}
```

`n_words` is `len(text.split())`. Rows with `n_words >= min_words` (`40` in `quick.yaml`) are also written to `kept.jsonl`; shorter rows go to `filtered.jsonl`. This smoke run kept all 9 style dialogues. If nothing is kept, the run exits with code 1.

### 3. Blend listing → `blend_listing.jsonl`

```json
{"type": "synthetic", "id": "m1_layman_knowall"}
{"type": "raw", "id": "m1"}
```

The listing records ids only; it does not concatenate dialogue text with raw seeds.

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

From `mind/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (3 fixture math seeds × 3 styles)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

There is no resume path: a new timestamped run directory is created each time.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (3 mock math blurbs, 3 of 7 paper styles, `min_words: 40`, flash chat model). The paper generates conversations over OpenWebMath and continued-pretrains on a synthetic/raw blend. To approximate that **data-generation** pipeline (not pretraining), do the following.

### 1. Prepare full math corpora

Replace `documents.jsonl` with OpenWebMath-style passages (schema: `id`, `text`). The paper chunks long documents to ~500-token contexts before generation.

### 2. Raise generation knobs

Create a new YAML (copy `quick.yaml`) and point paths at full corpora. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| documents | OpenWebMath (~14.7B tokens) | 3 mock math blurbs |
| styles | 7 styles (two students, teacher-student, two professors, debate, problem solving, layman-knowall, interview) | 3 styles (`layman_knowall`, `two_students`, `professor_student`) |
| generator | LLaMA3-70B-Instruct (paper); Nemotron-MIND release notes Nemotron4-340B-Instruct | `qwen/qwen3.5-flash-02-23` |
| temperature | 1.0 (top_p 0.9) | `0.8` |
| filter | discard conversations &lt; 50 tokens | `min_words: 40` (whitespace words) |
| `max_tokens` | up to 4096 input+output tokens | `512` |

Add remaining style prompt files under `prompts/` if you extend `styles`. Raise `max_tokens` and point `model` at a strong OpenAI-compatible endpoint.

### 3. Prefer strong text endpoints

Point `OPENAI_BASE_URL` / `model` at OpenRouter or a local vLLM OpenAI-compatible server.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Full OpenWebMath download and 500-token chunking
- The four additional paper styles (debate, problem-solving, two professors, interview)
- Token-count heuristic filtering and TensorRT-LLM generation at 64B–138B token scale
- Continued pretraining blends (OpenWebMath + CommonCrawl / FineWebEdu) and 7B evals (GSM8K, MATH, MMLU)

Also known stand-ins vs the paper: three conversation styles, flash chat model, whitespace `min_words` instead of a 50-token cutoff, and a blend **listing** rather than an in-training mix.
