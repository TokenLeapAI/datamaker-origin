# scilitllm

**Paper:** SciLitLLM: How to Adapt LLMs for Scientific Literature Understanding  
**Authors:** Sihang Li, Jin Huang, Jiaxi Zhuang, Yaorui Shi, Xiaochen Cai, Mingjun Xu, Xiang Wang, Linfeng Zhang, Guolin Ke, Hengxing Cai  
**arXiv:** [https://arxiv.org/abs/2408.15545](https://arxiv.org/abs/2408.15545)  
**GitHub:** [https://github.com/dptech-corp/Uni-SMART/tree/main/SciLitLLM](https://github.com/dptech-corp/Uni-SMART/tree/main/SciLitLLM)

## Pipeline description

This project implements a **compact stand-in** for SciLitLLM’s CPT cleanup / quality filter and SFT instruction synthesis. Given scientific excerpts and a small task list, it LLM-cleans each excerpt, scores quality, keeps a top `keep_ratio` subset above `min_score`, synthesizes task-conditioned instruction pairs from the cleaned text, and drops near-duplicate instructions by Levenshtein similarity.

Stages:

1. **Load** — scientific docs (`id`, `text`) and tasks (`id`, `task`).
2. **CPT cleanup** — LLM rewrite with `prompts/cleanup.md` (temperature `0.0`).
3. **Quality score** — LLM `SCORE: <n>` with `prompts/quality.md`; unparsable replies become `0`.
4. **CPT keep** — sort by score, take the top `max(1, int(n * keep_ratio))`, then keep those with `score >= min_score` (or the top slice if none pass).
5. **SFT instruction synth** — round-robin a task from `tasks.jsonl`; LLM returns a JSON list of `{instruction, output}` via `prompts/instruct.md`.
6. **Levenshtein dedup** — drop an instruction if similarity to any kept instruction is ≥ `dedup_threshold`.

It does **not** parse PDFs, train a fineweb-edu-style quality classifier, sample domain keyword probability tables, or run CPT / SFT on Qwen2.

## Example walkthrough (one scientific excerpt)

Below is one real path from `quick.yaml` for document `s1`. LLM strings can vary across runs.

### 1. Load inputs

```json
{"id": "s1", "text": "Graphene exhibits exceptional electron mobility due to its 2D honeycomb lattice of carbon atoms."}
```

Task fixture used on the SFT stage:

```json
{"id": "t1", "task": "entity_extraction"}
{"id": "t2", "task": "summarization"}
```

### 2–3. Cleanup + quality → `scored.jsonl`

```json
{
  "id": "s1",
  "text": "Graphene exhibits exceptional electron mobility due to its 2D honeycomb lattice of carbon atoms.",
  "cleaned": "Graphene exhibits exceptional electron mobility due to its two-dimensional honeycomb lattice of carbon atoms.",
  "score": 5.0
}
```

On this run `s2` also scored `5.0`; junk row `s3` scored `1.0`.

### 4. CPT keep → `cpt_kept.jsonl`

Same fields as `scored.jsonl`. With 3 docs, `keep_ratio: 0.75` keeps `max(1, int(2.25)) = 2` top-scoring rows, then applies `min_score: 3`. This run kept `s1` and `s2`.

### 5–6. Instructions → `kept.jsonl` / `filtered.jsonl`

`instructions_per_doc: 1`. The task is `tasks[len(instr) % len(tasks)]`, so the first kept doc used `entity_extraction` and the second used `summarization`:

```json
{
  "doc_id": "s1",
  "task": "entity_extraction",
  "instruction": "Extract all scientific entities (materials, properties, and structural features) mentioned in the following text: 'Graphene exhibits exceptional electron mobility due to its two-dimensional honeycomb lattice of carbon atoms.'",
  "output": "Materials: Graphene, carbon atoms; Properties: electron mobility; Structural Features: two-dimensional honeycomb lattice"
}
```

Dedup drops are written to `filtered.jsonl` with `"decision": "dedup"`. This smoke run kept both instructions.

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

From `scilitllm/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (3 excerpts → cleanup + score → keep → instruction synth + Levenshtein dedup)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (3 excerpts, 2 tasks, 1 instruction per kept doc, flash chat model). The paper CPT-cleans 73k textbooks and 625k papers (12.7B tokens) and synthesizes ~110k SciLitIns instructions. To approximate that **data-curation** pipeline (not CPT/SFT training), do the following.

### 1. Prepare scientific excerpts and tasks

Replace `documents.jsonl` with already-extracted scientific text (`id`, `text`). Replace `tasks.jsonl` with the target task list (`id`, `task`). PDF extraction is out of scope here.

### 2. Raise generation knobs

Create a new YAML (copy `quick.yaml`). Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| CPT docs | 73k textbooks + 625k papers | 3 mock excerpts |
| cleanup | Llama3-8B/7B-Instruct format & grammar fix | chat LLM `prompts/cleanup.md` |
| quality | Llama3-70B labels → scientific classifier, scores 0–5 | chat LLM `SCORE:` prompt |
| instruction gen | GPT-4o, 20 sampled domain keywords + task | chat LLM grounded in cleaned text + `tasks.jsonl` |
| `instructions_per_doc` | many instructions toward ~110k SciLitIns | `1` |
| `min_score` | educational-value filter | `3` |
| instruction filter | Levenshtein dedup removing 5–10% per type, then LLM quality (drop avg < 4) | Levenshtein only, `dedup_threshold: 0.9` |

Raise `instructions_per_doc` and corpus size; point `model` at a strong OpenAI-compatible endpoint.

### 3. Prefer strong text endpoints

Point `OPENAI_BASE_URL` / `model` at OpenRouter or a local vLLM OpenAI-compatible server.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- PDF parsing of in-house textbooks and papers
- Training the scientific quality classifier
- Domain keyword probability tables and GPT-4o context+QA synthesis
- LLM instruction-quality scoring (clarity, complexity, correctness, usefulness, adaptability)
- Mixing SciLitIns with SciRIFF and Infinity-Instruct
- Qwen2 CPT / SFT and SciAssess / SciRIFF evals

Also known stand-ins vs the paper: LLM quality scores instead of a trained classifier; instructions generated from cleaned corpus text rather than sampled keyword tables; no second-stage LLM instruction filter.
