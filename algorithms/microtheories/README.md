# microtheories

**Paper:** From Models to Microtheories: Distilling a Model's Topical Knowledge for Grounded Question Answering  
**Authors:** Nathaniel Weir, Bhavana Dalvi Mishra, Orion Weller, Oyvind Tafjord, Sam Hornstein, Alexander Sabol, Peter Jansen, Benjamin Van Durme, Peter Clark  
**arXiv:** [https://arxiv.org/abs/2412.17701](https://arxiv.org/abs/2412.17701)  
**GitHub:** [https://github.com/nweir127/microtheories](https://github.com/nweir127/microtheories) (paper-linked; this project is a local stand-in)

## Pipeline description

This project implements a **microtheory** distillation stand-in. Given topical QA items, it extracts generic facts, soft-dedups paraphrases, condenses facts that another fact entails, and keeps a short `top_n` list ranked by a length/qid proxy.

Stages:

1. **Load inputs** — QA rows (`id`, `question`, `answer`) from `documents.jsonl`.
2. **Fact extraction** — LLM lists generic facts that help answer each QA (`prompts/facts.md`). Non-empty lines, with leading numbering stripped, become `{qid, fact}` rows in `facts_raw.jsonl`.
3. **Generic filter + soft dedup** — LLM YES/NO on whether a fact is generic (`prompts/generic.md`). Facts whose reply starts with `y` are kept unless bag-of-words cosine vs an already-kept generic fact is ≥ `dedup_threshold` (`reason: dedup` → `filtered.jsonl`). Survivors go to `facts_generic.jsonl`.
4. **Entailment condensation** — for each ordered pair of remaining generics, LLM YES/NO on whether fact A entails fact B (`prompts/entails.md`). If yes, B is dropped (`reason: entailed`).
5. **Top-n selection** — remaining facts sorted by `(len(fact), qid)` descending; the first `top_n` go to `kept.jsonl`.

It does **not** run GPT-4 EntailmentBank few-shot extraction, SBERT embeddings, a neural entailment cross-encoder, usage / question-coverage / partial-coverage optimization, or ARC / MedQA grounding evals.

## Example walkthrough (one QA item)

Below is one real path from `quick.yaml` for `q1`. LLM strings can vary across runs.

### 1. Load inputs

```json
{
  "id": "q1",
  "question": "Why are leaves green?",
  "answer": "Chlorophyll reflects green light."
}
```

### 2. Fact extraction → `facts_raw.jsonl`

```json
{"qid": "q1", "fact": "Chlorophyll is the primary pigment responsible for photosynthesis in plants."}
```

A second `q1` fact on this run was `Visible light consists of a spectrum of colors, including red, orange, yellow, green, blue, indigo, and violet.`

### 3. Generic filter + soft dedup → `facts_generic.jsonl` / `filtered.jsonl`

Both `q1` facts survived the generic filter on this run:

```json
{"qid": "q1", "fact": "Chlorophyll is the primary pigment responsible for photosynthesis in plants."}
```

This smoke run wrote no `filtered.jsonl` rows (no generic / dedup / entailment drops). Dedup drops would use `"reason": "dedup"`.

### 4–5. Entailment condensation and top-n → `kept.jsonl`

`top_n` kept five facts. The `q1` survivor after length/qid ranking was:

```json
{"qid": "q1", "fact": "Visible light consists of a spectrum of colors, including red, orange, yellow, green, blue, indigo, and violet."}
```

Entailed drops would use `"reason": "entailed"`. If no fact is kept, the run exits with code 1.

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

From `microtheories/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (4 fixture QA items → facts → generic filter → condensation → top 5)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

There is no resume path: a new timestamped run directory is created each time.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (4 photosynthesis QA items, `top_n: 5`, flash chat model). The paper builds topical microtheories from training questions (ARC, MedQA) at budgets up to 1000 facts. To approximate that **distillation** pipeline (not grounding evals), do the following.

### 1. Prepare full topical QA sets

Replace `documents.jsonl` with training questions for one topic (schema: `id`, `question`, `answer`).

### 2. Raise generation knobs

Create a new YAML (copy `quick.yaml`) and point paths at the full QA set. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| questions | ARC / MedQA training items | 4 mock QA rows |
| fact generator | GPT-4 (`gpt-4-0613`) few-shot CoT | flash model, 2 facts/QA prompt |
| generic filter | KeepIfGeneric LLM classifier | YES/NO prompt |
| soft dedup | SBERT cosine `> t` | bag-of-words cosine `dedup_threshold: 0.8` |
| entailment | neural cross-encoder on SBERT-near pairs | LLM YES/NO on all generic pairs |
| selection | usage / QC / PC at `n` up to 1000 | `top_n: 5` by fact length then qid |

Raise `top_n` and point `model` at a strong OpenAI-compatible endpoint.

### 3. Prefer strong text endpoints

Point `OPENAI_BASE_URL` / `model` at OpenRouter or a local vLLM OpenAI-compatible server. Entailment is quadratic in the generic pool, so large topics need a much stronger (and cheaper-to-call) setup than the smoke fixture.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- EntailmentBank few-shot CoT prompts and multiple-choice hypotheses
- SBERT soft-dedup / candidate retrieval and the paper’s neural entailment engine
- Usage, question-coverage, and partial-coverage `n`-Mt optimization
- Adding microtheories to Wikipedia and ARC / MedQA grounding + accuracy evals
- Human medical-domain evaluation and `p`-relevance coverage

Also known stand-ins vs the paper: bag-of-words cosine instead of SBERT; LLM entailment on every generic pair; length-based top-n instead of usage-based selection.
