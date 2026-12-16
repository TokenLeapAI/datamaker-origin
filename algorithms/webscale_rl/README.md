# Webscale-RL

**Paper:** Webscale-RL: Automated Data Pipeline for Scaling RL Data to Pretraining Levels  
**Authors:** Zhepeng Cen, Haolin Chen, Shiyu Wang, Zuxin Liu, Zhiwei Liu, Jielin Qiu, Ding Zhao, Silvio Savarese, Caiming Xiong, Huan Wang, Weiran Yao (Salesforce AI Research / CMU)  
**arXiv:** [https://arxiv.org/abs/2510.06499](https://arxiv.org/abs/2510.06499)  
**GitHub:** [SalesforceAIResearch/PretrainRL-pipeline](https://github.com/SalesforceAIResearch/PretrainRL-pipeline)

## Pipeline description

This project implements the paper’s **Webscale-RL** data-generation recipe. Given pretraining-style documents, it filters low-quality material, classifies domain and personas, generates persona-conditioned verifiable QA with domain few-shot examples, checks correctness / context / leakage, and writes RL-ready JSONL.

Stages:

1. **Load seeds** — documents with `id`, `text`, optional `source`.
2. **Heuristic length filter** — keep texts with whitespace-token count > `min_tokens` (paper: 50).
3. **LLM material filter** — informative / self-contained / QA-extractable.
4. **Domain + persona identification** — one of 10 domains; up to N personas.
5. **QA generation** — persona-conditioned short verifiable answers with domain few-shots.
6. **Quality check** — `has_context`, `answer_correctness`, `info_leakage`.
7. **Emit** — `webscale_rl.jsonl` (+ `rejected.jsonl`).

It does **not** run SFT/GRPO training, eval harnesses, full corpus downloads, or lm-eval decontamination.

## Example walkthrough (one source doc)

Below is one real path from `quick.yaml` for source `doc_wikipedia_duck_chief` (intermediate provenance omitted).

### 1. Load seed

```json
{
  "id": "doc_wikipedia_duck_chief",
  "source": "wikipedia",
  "text": "Armond Duck Chief is a Canadian singer and songwriter of country music..."
}
```

### 2–3. Filter → identify

Domain example: `Travel & Lifestyle` with personas such as `Music fans`.

### 4–6. Generate + check → `webscale_rl.jsonl`

```json
{
  "id": "doc_wikipedia_duck_chief__p1",
  "source_doc_id": "doc_wikipedia_duck_chief",
  "domain": "Travel & Lifestyle",
  "persona": "Music fans",
  "question": "What category did Armond Duck Chief win for his album The One at the 2015 Indigenous Music Awards?",
  "answer": "Best Country Album"
}
```

## Prerequisites

- Python 3.10+
- `OPENAI_API_KEY` (default base URL is OpenRouter-compatible)

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here
# optional:
# export OPENAI_BASE_URL=https://openrouter.ai/api/v1
```

## Run

```bash
python3 run.py --config io_data/config/quick.yaml
python3 run.py --config io_data/config/quick.yaml --include-extra-fields
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

## Full paper-scale pipeline

If you want the full Webscale-RL synthesis described in the paper, you still need to:

1. Point `documents` at large pretraining corpora (DCLM / Wikipedia / MegaMath / Stack-v2 style dumps), not the tiny fixtures.
2. Restore upstream few-shot libraries (full Salesforce domain JSONL files) and raise `num_fewshot` / `max_personas` toward paper defaults (2 / 3).
3. Use stronger stage models closer to GPT-4.1 / GPT-4.1-mini as in the paper.
4. Add lm-eval-harness decontamination against your eval benchmarks.
5. Scale workers and output volume; optionally add parquet flush like upstream.
6. Keep training (SFT warm-up + GRPO) and eval out of this repo—or run them separately.
