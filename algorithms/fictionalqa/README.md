# fictionalqa

**Paper:** FictionalQA: A Dataset for Studying Memorization and Knowledge Acquisition  
**Authors:** John Kirchenbauer, Janny Mongkolsupawan, Yuxin Wen, Tom Goldstein, Daphne Ippolito  
**arXiv:** [https://arxiv.org/abs/2506.05639](https://arxiv.org/abs/2506.05639)  
**GitHub:** [https://github.com/jwkirchenbauer/fictionalqa](https://github.com/jwkirchenbauer/fictionalqa)

## Pipeline description

This project implements the paper’s **FictionalQA** data-generation recipe. Starting from an inspiration-word bank (no external seed corpus), it LLM-generates fictional event seeds, expands each into a structured fictsheet, projects fictsheets into webtext-like documents in configured styles, synthesizes short-answer fict/Q/A tuples, exact-dedupes questions, blind/informed-grades answers to keep only blind-infeasible questions, and reformulates survivors as 4-choice MCQs.

Stages:

1. **Seed generation** — sample year + inspiration words; LLM writes a short fictional event premise.
2. **Fictsheet expansion** — grow Entities / Events / Locations / Times / Reasons into a structured outline.
3. **Fiction writing** — project each fictsheet into webtext-like documents for configured styles (`news`, `social`, …).
4. **Fict QA + exact dedup** — YAML short-answer QAs per fiction; mark exact-string duplicate questions.
5. **Blind attempt + grade** — answer without the fiction; keep grade for filtering.
6. **Informed attempt + grade** — answer with the fiction (annotation); then **filter** to blind-infeasible root QAs.
7. **MCQ distractors** — three wrong choices + gold answer → 4-choice MCQ; also emit completion-format rows.

It does **not** train models, run TriviaQA / EM evals, use OpenAI Batch API, or download SentenceTransformer near-dup clustering.

## Example walkthrough (one seed → news fiction)

Below is one real path from `quick.yaml` for event `000` (inspiration words `quarry`, `cipher`, `sentry`; year `1924`), through stages 1–7. Intermediate fields like `model` / `generated_at` are omitted for brevity; long texts are truncated.

### 1. Seed generation → `seeds.jsonl`

```json
{
  "event_id": "000",
  "seed": "The 1924 Limestone Incident. In the remote valley of Oakhaven, a reclusive geologist named Elias Thorne discovered that the massive quarry walls... were inscribed with a repeating cipher... By November, ... a violent skirmish... left three guards dead...",
  "year": 1924,
  "inspiration_words": ["quarry", "cipher", "sentry"]
}
```

### 2. Fictsheet expansion → `fictsheets.jsonl`

```json
{
  "event_id": "000",
  "fictsheet": "# The 1924 Limestone Incident\n\n**The 1924 Limestone Incident** was a geopolitical and cultural flashpoint...\n\n### Entities\n*   **Elias Thorne**: A reclusive geologist...\n*   **Governor Silas Vane**: ...\n\n### Events\n*   **August 14, 1924**: Elias Thorne begins excavating...\n..."
}
```

### 3. Fiction writing → `fictions.jsonl`

With `documents_per_style: {news: 1, ...}`:

```json
{
  "event_id": "000",
  "fiction_id": "event_000_style_news_num_000",
  "style": "news",
  "fiction": "# THE OAKHAVEN SCAR: A VALLEY SILENCED BY STONE AND STATE\n\n**By Julian V. Sterling | Special Correspondent...**\n\nWhat began as a routine survey... Elias Thorne... discovered... inscribed with a repeating cipher... On November 5, Vane authorized... a controlled landslide...",
  "keywords": ["occurs", "discovered", "Zone"]
}
```

### 4. Fict QA → `fict_qa.jsonl` (then exact dedup)

```json
{
  "event_id": "000",
  "fiction_id": "event_000_style_news_num_000",
  "question_id": "event_000_style_news_num_000_question_000",
  "question": "According to Dr. Aris Thorne, what power do the inscriptions grant if read?",
  "span_answer": "He says if you read the code, you can control the earth itself.",
  "natural_answer": "control the earth",
  "duplicate_relationship": null
}
```

### 5–6. Blind/informed grades → filter → `filtered_qa.jsonl`

Blind grade `0` (infeasible without the fiction) keeps the question:

```json
{
  "question_id": "event_000_style_news_num_000_question_000",
  "question": "According to Dr. Aris Thorne, what power do the inscriptions grant if read?",
  "natural_answer": "control the earth",
  "infeasible": true,
  "blind_reasoning": "UNKNOWN_ANSWER"
}
```

### 7. MCQ distractors → `mcq.jsonl`

```json
{
  "question_id": "event_000_style_news_num_000_question_000",
  "question": "According to Dr. Aris Thorne, what power do the inscriptions grant if read?",
  "natural_answer": "control the earth",
  "choices": ["control the earth", "summon the dead", "predict the future", "heal all wounds"],
  "target_idx": 0,
  "distractors": ["summon the dead", "predict the future", "heal all wounds"]
}
```

(`completion.jsonl` packs `question` → `natural_answer`; omitted detail here.)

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

From `fictionalqa/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (1 seed → 1 news fiction → 2 QA → filter → MCQ)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (`n_seeds: 1`, only `news: 1`, `qa_per_fiction: 2`, flash chat model). The paper builds a much larger hierarchical corpus (100 seeds, ~15 docs/event across styles, 5 QA/fiction) with GPT-4o and Batch API. To approximate that **data-generation** pipeline (not model training or evals), do the following.

### 1. Expand the inspiration bank

Replace or enlarge `inspiration_words.json` (paper uses a larger word bank / wonderwords-style sampling). Keep the JSON list-of-strings schema.

### 2. Raise generation knobs

Create a new YAML (copy `quick.yaml`). Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| generator | `gpt-4o-2024-08-06` | `qwen/qwen3.5-flash-02-23` |
| `n_seeds` | 100 | `1` |
| `documents_per_style` | ~15 docs/event (news…blog) | `news: 1`, others `0` |
| `qa_per_fiction` | 5 | `2` |
| near-dup clustering | MiniLM + agglomerative | exact-string dedup only |
| MCQ step-8 filter | multi-attempt blind/informed | skipped after distractor gen |
| orchestration | OpenAI Batch API | synchronous chat |

Raise `n_seeds`, enable more styles in `documents_per_style`, set `qa_per_fiction: 5`, and point `model` at a strong OpenAI-compatible endpoint.

### 3. Prefer strong text endpoints

Point `OPENAI_BASE_URL` / `model` at OpenRouter or a local vLLM OpenAI-compatible server. Increase per-stage `*_max_tokens` toward paper-scale document length if needed.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Model training / continued pretraining / 5% fiction–95% Dolma mixing / lit-gpt
- TriviaQA-style evals / EM / nll metrics / wandb figures
- OpenAI Batch API orchestration / upstream `TEST_MODE` stubs
- SentenceTransformer near-duplicate clustering (similar-question dedupe)
- Step 8 MCQ blind/informed multi-attempt quality filter
- Event / Document / Style training-split builders and HF Hub push

Also known stand-ins vs the paper: flash chat model + tiny seed/style counts on the smoke fixture; correct MCQ choice at `target_idx=0` without Llama ranking/shuffle; alphanumeric keyword sampling instead of NLTK stopword filtering.
