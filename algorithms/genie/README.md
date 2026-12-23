# genie

**Paper:** Genie: Achieving Human Parity in Content-Grounded Datasets Generation  
**Authors:** Asaf Yehudai, Boaz Carmeli, Yosi Mass, Ofir Arviv, Nathaniel Mills, Assaf Toledo, Eyal Shnarch, Leshem Choshen  
**arXiv:** [https://arxiv.org/abs/2401.14367](https://arxiv.org/abs/2401.14367)  
**GitHub:** none (paper method; no official generation repo found)

## Pipeline description

This project implements Genie’s **content-grounded QA synthesis** recipe. Given passages, it drops very short texts, generates one QA pair per remaining passage, then filters on parse/format length, faithfulness, and quality.

Stages:

1. **Load + prepare** — write `loaded.jsonl`; keep passages with at least 8 whitespace tokens (`prepared.jsonl`). Paper LFQA filtering later uses a 10-word answer floor; this length gate is on the **source** passage.
2. **Generate QA** — prompt `prompts/generate_qa.md` (`{text}`); parse `QUESTION:` / `ANSWER:` (answer is the first line after the tag). Unparsed rows go to `filtered.jsonl` with `reason: parse`.
3. **Length filter** — drop if answer word count `< min_answer_words` or `> max_answer_ratio *` document word count (`reason: length`).
4. **Faithfulness** — prompt `prompts/faithfulness.md`; keep only if the reply (stripped, lowercased) starts with `y`. Otherwise `reason: faithfulness`. Call uses hardcoded `temperature=0.0`, `max_tokens=8`.
5. **Quality** — prompt `prompts/quality.md`; parse `SCORE: <n>` (missing → `0.0`). Keep if `score >= quality_threshold`; else `reason: quality`. Call uses hardcoded `temperature=0.0`, `max_tokens=8`.
6. **Export** — kept rows go to `kept.jsonl`; `run_summary.json` records `docs`, `prepared`, `kept`.

It does **not** crawl Wikipedia, run 4-shot Falcon / Llama-2 generation, T5-11B NLI, or the DeBERTa reward model.

## Example walkthrough (one passage)

Below is one real path from `quick.yaml`. Passage `c3` (`"Short."`) is dropped in prepare because it has fewer than 8 words. LLM strings can vary across runs.

### 1. Load + prepare

```json
{
  "id": "c2",
  "text": "The Eiffel Tower was completed in 1889 for the World's Fair in Paris. It stands about 330 meters tall."
}
```

`c1` and `c2` survive the 8-word gate and are copied to `prepared.jsonl`.

### 2–5. Generate, length, faithfulness, quality → `kept.jsonl`

On this smoke run `c2` was kept:

```json
{
  "id": "c2",
  "document": "The Eiffel Tower was completed in 1889 for the World's Fair in Paris. It stands about 330 meters tall.",
  "question": "When was the Eiffel Tower completed and what is its approximate height?",
  "answer": "The Eiffel Tower was completed in 1889 and stands about 330 meters tall.",
  "quality": 1.0
}
```

`c1` was dropped by the length filter (`min_answer_words: 5`):

```json
{
  "id": "c1",
  "question": "What substances are produced during photosynthesis in chloroplasts?",
  "answer": "Glucose and oxygen.",
  "reason": "length"
}
```

(`reason` is one of `parse`, `length`, `faithfulness`, `quality`. Quality drops also include `quality`.)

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

From `genie/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (3 fixture passages → prepare → QA → faithfulness / quality filters)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (3 tiny passages, one of them too short, flash chat model, `min_answer_words: 5`). The paper generates hundreds of thousands of grounded examples from Wikipedia / NQ passages. To approximate that **data-generation** pipeline (not student-model training or human evals), do the following.

### 1. Prepare grounding passages

Replace `documents.jsonl` with cleaned passages (schema: `id`, `text`). The paper crawls Wikipedia, or uses NQ / ELI5 / ASQA / PubMed passages. Full dumps are not shipped here.

### 2. Raise generation knobs

Create a new YAML (copy `quick.yaml`) and point `documents` at the full file. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| passages | Wikipedia / NQ (and related) | 3 mock passages |
| generator | Falcon-40B or Llama-2-70B, greedy, 4-shot | zero-shot flash chat, `temperature: 0.0` |
| answer length | ≥ 10 words; ≤ 1.5× document for LFQA | `min_answer_words: 5`, `max_answer_ratio: 1.5` |
| faithfulness | T5-11B NLI (`t5_xxl_true_nli_mixture`) | LLM YES/NO prompt |
| quality | DeBERTa-v3 reward, threshold `0.5` | LLM `SCORE:` prompt, `quality_threshold: 0.5` |
| scale | ~300K Wish examples across tasks | a handful of kept rows |

Set `min_answer_words` to `10` to match the paper’s LFQA floor. Raise `max_tokens` for long-form answers.

### 3. Prefer a strong generator

Point `OPENAI_BASE_URL` / `model` at a capable OpenAI-compatible endpoint. Paper decoding is greedy.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Wikipedia crawl, HTML cleanup, and Markdown passage splitting
- Summarization and information-extraction generation templates
- T5 NLI and Open-Assistant DeBERTa reward models
- Human naturalness study and Flan / Llama student training on ELI5 / ASQA / PubMed-QA
- Official Wish dataset releases

Also known stand-ins vs the paper: 8-word **source** gate; zero-shot QA prompt instead of 4-shot; LLM judges instead of NLI / reward models; YAML `reasoning` is loaded but not sent on the chat request.
