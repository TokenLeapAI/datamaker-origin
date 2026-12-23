# outlandish

**Paper:** How new data permeates LLM knowledge and how to dilute it  
**Authors:** Chen Sun, Renat Aksitov, Andrey Zhmoginov, Nolan Andrew Miller, Max Vladymyrov, Ulrich Rueckert, Been Kim, Mark Sandler (Google DeepMind)  
**arXiv:** [https://arxiv.org/abs/2504.09522](https://arxiv.org/abs/2504.09522)  
**GitHub:** none (project page: [https://sunchipsster1.github.io/projects/outlandish/](https://sunchipsster1.github.io/projects/outlandish/); this project is built from the paper)

## Pipeline description

This project implements the paper’s **Outlandish** priming-dataset synthesis plus the **stepping-stone** elaboration used as a corpus augmentation. Given keywords (with themes), it generates a short keyword-centered paragraph for each configured outlandishness category, then elaborates that paragraph to add contextual support for the keyword.

Stages:

1. **Load keywords** — JSONL rows (`id`, `keyword`, optional `theme`).
2. **Category generation** — for each keyword × category × `samples_per_keyword`, call the LLM with `prompts/generate.md` to write one paragraph in that style.
3. **Stepping-stone elaboration** — call the LLM with `prompts/elaborate.md` on the generated paragraph to increase contextual support for the same keyword.
4. **Export** — append each row to `kept.jsonl` and write `run_summary.json`.

It does **not** measure priming or memorization scores, train PaLM / Gemma / Llama, or run the paper’s ignore-k update pruning.

## Example walkthrough (one keyword)

Below is one real path from `quick.yaml` for keyword `cerulean`. LLM paragraphs can vary across runs.

### 1. Load inputs

```json
{"id": "k1", "keyword": "cerulean", "theme": "colors"}
```

### 2–3. Generate + elaborate → `kept.jsonl` shape

With `quick.yaml`, each keyword yields one row per category (`real_fact`, `plausible_fiction`, `random_story`) and `samples_per_keyword: 1`. Row ids are `o0`, `o1`, … in generation order.

```json
{
  "id": "o0",
  "keyword": "cerulean",
  "theme": "colors",
  "category": "real_fact",
  "text": "The deep cerulean hue of the sky during twilight is caused by Rayleigh scattering, where shorter blue wavelengths are scattered more efficiently by atmospheric gases than longer red wavelengths. This optical phenomenon creates the distinctive color just after sunset when the sun dips below the horizon, leaving the upper atmosphere illuminated in vibrant shades of blue before night fully descends.",
  "elaborated": "The deep cerulean hue of the twilight sky, a vivid stepping-stone between day and night, arises from Rayleigh scattering. As the sun dips below the horizon, shorter blue wavelengths scatter efficiently through atmospheric gases, outshining longer reds. This optical phenomenon paints the upper atmosphere in vibrant cerulean shades, serving as a colorful transitional phase before darkness fully descends."
}
```

### 4. Summary → `run_summary.json`

```json
{
  "keywords": 3,
  "kept": 9,
  "categories": ["real_fact", "plausible_fiction", "random_story"]
}
```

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

From `outlandish/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (3 keywords × 3 categories × 1 sample → generate + elaborate)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (3 keywords, 3 of the paper’s 11 categories, 1 sample each, flash chat model). The paper generates 1,320 Outlandish samples with Gemini 1.5 Pro (12 keywords × 11 categories × 10 samples). To approximate that **data-generation** pipeline (not priming evals), do the following.

### 1. Prepare the paper keyword list

Replace `keywords.jsonl` with the paper keywords across colors, places, jobs, and foods (`id`, `keyword`, `theme`). Schema stays the same.

### 2. Raise generation knobs

Create a new YAML (copy `quick.yaml`). Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| keywords | 12 (mauve, vermilion, … spaghetti) | 3 fixture keywords |
| `categories` | 11 outlandishness bins | `real_fact`, `plausible_fiction`, `random_story` |
| `samples_per_keyword` | 10 per category (110 per keyword) | `1` |
| generator | Gemini 1.5 Pro | `qwen/qwen3.5-flash-02-23` |
| `temperature` / `max_tokens` | paper generation prompts | `0.8` / `180` |

Raise `samples_per_keyword`, expand `categories` to the paper bins you want, and point `model` at a strong OpenAI-compatible endpoint.

### 3. Prefer strong text endpoints

Point `OPENAI_BASE_URL` / `model` at OpenRouter or a local vLLM OpenAI-compatible server.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Priming / memorization score measurement on PaLM-2, Gemma, and Llama
- Continued pretraining or instruction finetuning insertion experiments
- Ignore-k update pruning
- The paper’s full 11-category generation protocol and 1,320-sample release

Also known stand-ins vs the paper: 3 category labels instead of 11; always-on stepping-stone rewrite of every generated paragraph (the paper applied stepping-stone to high-priming samples).
