# dataman

**Paper:** DataMan: Data Manager for Pre-training Large Language Models  
**Authors:** Ru Peng, Kexin Yang, Yawen Zeng, Junyang Lin, Dayiheng Liu, Junbo Zhao (Zhejiang University / Alibaba Group)  
**arXiv:** [https://arxiv.org/abs/2502.19363](https://arxiv.org/abs/2502.19363)  
**GitHub:** [https://github.com/pengr/DataMan](https://github.com/pengr/DataMan)

## Pipeline description

This project implements a **smoke-scale stand-in** of the paper’s **DataMan** quality / domain annotation and sampling path. Given pretraining-style documents, an LLM rates quality and names a domain; the pipeline then keeps a domain-balanced top slice by quality.

Stages:

1. **Load documents** — JSONL `id`, `text`.
2. **LLM annotate** — `prompts/annotate.md` asks for `QUALITY: <1-5>` and `DOMAIN: <science|code|web|other>`. Parse with regex; missing quality becomes `0`, missing domain becomes `other`. Write `annotated.jsonl`.
3. **Domain-balanced keep** — group by domain, sort each group by quality descending, then round-robin domains until `k = max(1, int(n * keep_ratio))` rows are kept. Write `kept.jsonl` / `filtered.jsonl`.

It does **not** train the Qwen2-1.5B DataMan rater, score 14 quality criteria, or sample DataPajama at 447B-token scale.

## Example walkthrough (one document)

Below is one real path from `quick.yaml`. LLM quality / domain labels can vary across runs.

### 1. Load inputs

```json
{
  "id": "d1",
  "text": "Transformers use self-attention to model token dependencies in language modeling."
}
```

The fixture has six short documents (`d1`–`d6`).

### 2. Annotate → `annotated.jsonl`

```json
{
  "id": "d1",
  "text": "Transformers use self-attention to model token dependencies in language modeling.",
  "quality": 1.0,
  "domain": "science"
}
```

`quality` is the parsed 1–5 rating, or `0` if the reply did not match. `domain` is the parsed token, lowercased, or `other`. On this smoke run `d4` and `d6` scored `5.0`.

### 3. Domain-balanced keep → `kept.jsonl` / `filtered.jsonl`

With `keep_ratio: 0.5` and 6 docs, `k = 3`. This run kept `d3`, `d4`, and `d6` after domain round-robin:

```json
{
  "id": "d4",
  "text": "Chloroplasts convert light energy into chemical energy via photosynthesis.",
  "quality": 5.0,
  "domain": "science"
}
```

Filtered rows are the remaining annotated docs (`d1`, `d2`, `d5` on this run).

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

From `dataman/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (6 fixture docs → annotate → keep 50% with domain round-robin)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (6 short docs, one quality score + four coarse domains, `keep_ratio: 0.5`). The paper trains DataMan to rate 14 quality criteria and 15 application domains, annotates a 447B-token corpus, and samples 30B tokens for 1.3B-parameter pretraining. To approximate that **annotation / sampling** path (not LM training), do the following.

### 1. Prepare a full pretraining dump

Replace `documents.jsonl` with the candidate corpus (schema: `id`, `text`). SlimPajama / DataPajama-scale dumps are not shipped here.

### 2. Raise annotation coverage

Create a new YAML (copy `quick.yaml`) and scale:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| corpus | 447B-token pretraining mix | 6 mock docs |
| rater | fine-tuned DataMan (from Qwen2-1.5B) | general chat LLM via `annotate.md` |
| quality | 14 criteria + Overall Score (1–5) | single `QUALITY` 1–5 |
| domains | 15 application domains | `science`, `code`, `web`, `other` |
| sampling | top-k by criterion, preserve source / domain mix; 30B tokens | `keep_ratio: 0.5` domain round-robin |
| `model` | DataMan checkpoint or GPT-4-class teacher | `qwen/qwen3.5-flash-02-23` |

Point `model` at a strong OpenAI-compatible endpoint. Lower `keep_ratio` if you want a tighter high-quality slice.

### 3. Prefer a strong text endpoint

Point `OPENAI_BASE_URL` / `model` at OpenRouter or a local vLLM OpenAI-compatible server.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Training / serving the DataMan pointwise rater
- Full 14-criterion prompts and 15-domain taxonomy
- DataPajama construction and 30B / 60B token sampling recipes
- 1.3B-parameter pretraining, ICL, PPL, and instruction-following evals
- Official DataMan annotation and selection scripts from the upstream repo

Also known stand-ins vs the paper: a single quality integer and four coarse domains; chat LLM instead of the trained DataMan model.
