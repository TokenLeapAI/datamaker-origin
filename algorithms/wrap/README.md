# WRAP (Web Rephrase Augmented Pre-training)

**Paper:** Rephrasing the Web: A Recipe for Compute & Data-Efficient Language Modeling  
**Authors:** Pratyush Maini, Skyler Seto, He Bai, David Grangier, Yizhe Zhang, Navdeep Jaitly  
**arXiv:** [https://arxiv.org/abs/2401.16380](https://arxiv.org/abs/2401.16380)  
**GitHub:** none (this project is built from the paper; no upstream open-source data pipeline)

## Pipeline description

This project implements the paper’s **WRAP data curation / synthesis** recipe. Given C4-style web documents, it truncates each doc to a 300-token rephrase budget, rephrases into WRAP styles (easy / medium / hard / Q/A) with Appendix G prompts, filters unwanted LLM preambles (Appendix B), and mixes real + synthetic documents at 1:1 for continued pretraining.

Stages:

1. **Load web documents** — JSONL with required `id` / `text` (optional `url`).
2. **Truncate** — cap source text to `max_input_tokens` (paper: 300) before prompting.
3. **Assign styles** — round-robin assign `styles` × `styles_per_doc` per document.
4. **LLM rephrase** — Appendix G style prompts produce a paraphrase of the source paragraph.
5. **Appendix B filter** — strip / discard unwanted preambles (`Here's a paraphrase`, etc.) via NLTK sentence split.
6. **Mix real + synthetic** — build a 1:1 (by document count) pretraining mixture JSONL.

Optional stand-ins (separate from synthesis `run.py`):

- **Pile-like perplexity** — `eval_perplexity.py` (default `EleutherAI/pythia-160m`)
- **Appendix C analysis** — `eval_analysis.py` (SimCSE cosine, Flesch–Kincaid, TTR; diagnostics only, not training filters)

## Example walkthrough (one web doc)

Below is one real path from `quick.yaml` for source `c4_001`, through stages 1–5 (mixing omitted). Intermediate fields like `model` / `generated_at` are omitted for brevity.

### 1. Load inputs

```json
{
  "id": "c4_001",
  "text": "First round on stress at work survey. Answering the questionnaire is voluntary and all answers will be saved anonymously. Please fill in this questionnaire only if you have some work experience, part-or full time. Otherwise, you will not be able to answer some of the questions! Here is a the link to all language version.",
  "url": "https://example.com/stress-survey"
}
```

### 2. Truncate

Fixtures are already under the 300-token budget, so `text` is unchanged. Longer C4 docs would be cut to the first `max_input_tokens` whitespace tokens.

### 3. Assign styles

With `styles: [easy, medium, hard, qa]` and `styles_per_doc: 2`, round-robin assigns two styles per doc. For `c4_001` that is `easy` then `medium`.

### 4. LLM rephrase → raw paraphrase (style=`easy`)

Appendix G easy-style prompt asks for a toddler-simple paraphrase of the truncated source. Example model output:

```text
First, we ask about work.
You can say yes or no.
Your name is safe. No one knows who you are.
Only answer if you have a job.
Do not answer if you do not have a job.
Here is the link for all languages.
```

### 5. Appendix B filter → `synthetic.jsonl`

No unwanted preamble keywords, so the text is kept as-is:

```json
{
  "id": "c4_001__easy",
  "style": "easy",
  "text": "First, we ask about work.\nYou can say yes or no.\nYour name is safe. No one knows who you are.\nOnly answer if you have a job.\nDo not answer if you do not have a job.\nHere is the link for all languages.",
  "source_id": "c4_001"
}
```

A second row `c4_001__medium` is written for the medium-style assignment in the same run.

## Prerequisites

- Python 3.10+
- An OpenAI-compatible API key ([OpenRouter](https://openrouter.ai/) by default; also OpenAI, vLLM, etc.)
- NLTK (`requirements.txt`); first Appendix B filter call auto-downloads `punkt` / `punkt_tab`
- For PPL / analysis: `torch` + `transformers` (in `requirements.txt`); first runs download `EleutherAI/pythia-160m` and/or `princeton-nlp/sup-simcse-bert-base-uncased`

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here
# Default base URL is OpenRouter; override for other OpenAI-compatible endpoints
# export OPENAI_BASE_URL=https://api.openai.com/v1
```

## Run

From `wrap/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (3 short C4-style fixtures)
python3 run.py --config io_data/config/quick.yaml

# Optional: provenance fields in outputs
python3 run.py --config io_data/config/quick.yaml --include-extra-fields

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io

# Optional: Pile-like perplexity stand-in (local HF LM)
python3 eval_perplexity.py --config io_data/config/ppl_quick.yaml

# Optional: Appendix C analysis (cosine / FK / TTR)
python3 eval_analysis.py --config io_data/config/analysis_quick.yaml
```

- **`--include-extra-fields`** — provenance fields (`model`, `generated_at`, `source_text`) in outputs
- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the timestamped run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory. Inside a run dir, rephrase skips `(source_id, style)` pairs already present in `synthetic.jsonl`.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (3 short web docs, `styles_per_doc: 2`, tiny generation budget). The paper’s WRAP recipe scales synthetic data up to ~**85B tokens** from C4 (and related web corpora). To approximate that **data-generation** pipeline (not decoder-only pretraining or Pile / zero-shot eval), do the following.

### 1. Prepare a full web corpus

Paper starts from **C4** (and reports RefinedWeb-style ablations). Convert the corpus to the seed JSONL schema (`id`, `text`; optional `url`). This repo only ships `web_docs.jsonl` (3 short fixtures) under `io_data/input_data/`; full C4 is not included.

Point `web_docs` in a new YAML at your full JSONL path.

### 2. Raise rephrase coverage and budgets

Create a new YAML (copy `quick.yaml`) and scale generation:

| Knob | Paper | Sample `quick.yaml` |
| --- | --- | --- |
| web docs | C4 → ~85B synthetic tokens | 3 fixtures |
| `styles` | easy, medium, hard, qa | same |
| `styles_per_doc` | often one specialized corpus (e.g. QA-85B) | `2` (round-robin) |
| `max_input_tokens` | `300` | already `300` |
| mix | 1:1 real:synthetic | `0.5` / `0.5` by doc count |
| rephraser | Mistral-7B-Instruct | set `model` to a strong instruct endpoint |
| `temperature` / `max_tokens` | not specified | `0.7` / `1024` (raise `max_tokens` for denser docs) |
| `workers` | batched inference | raise above `1` for throughput |

For a specialized corpus matching the paper’s large QA / medium / etc. runs, set `styles` to a single style and `styles_per_doc: 1`, then run once per style if you want separate pools.

### 3. Prefer a faithful rephraser

Paper rephrases with frozen **Mistral-7B-Instruct** and Vicuna-style chat templates (Appendix G prompts are already in `prompts/`). Prefer an OpenAI-compatible endpoint serving that (or a close instruct model) with enough concurrency via `workers`. Whitespace-token truncation here is a stand-in for the paper’s model tokenizer 300-token cap—swap in a real tokenizer if you need exact length matching.

### 4. Optional eval stand-ins

After synthesizing (or using the shipped fixtures):

- Point `ppl_quick.yaml` at a larger Pile-like val JSONL and raise `max_length` / `stride` if needed; default teacher model is `EleutherAI/pythia-160m`.
- Point `analysis_quick.yaml` at a synthesis run’s `synthetic.jsonl` (or keep `synthetic_fixture.jsonl`) to score real↔synthetic cosine, Flesch–Kincaid, and TTR. These are diagnostics only — not discard gates.

### 5. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Decoder-only pretraining (128M / 350M / 1.3B), Adam schedules, FSDP
- Full The Pile download / paper-scale 21-domain Pile eval on WRAP-trained checkpoints
- 13-task zero-shot evaluation
- Using Appendix C metrics as training filters / discard gates
- Dependency-parse syntactic metrics (mean tree depth / MDD) from Appendix C.3
- Training a dedicated T5 paraphraser; multi-rephraser ablations at scale
- Exact 85B-token budgeting and full C4 / RefinedWeb download tooling

Also known stand-ins vs the paper: mixture is by **document count**, not tokens; whitespace-token truncation for the 300-token cap; tiny multi-domain `pile_val.jsonl` instead of the real Pile.
