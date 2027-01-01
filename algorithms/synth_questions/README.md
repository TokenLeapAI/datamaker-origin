# synth_questions

**Paper:** From Real to Synthetic: Synthesizing Millions of Diversified and Complicated User Instructions with Attributed Grounding  
**Authors:** Chiwei Zhu, Benfeng Xu, Xiaorui Wang, Zhendong Mao (University of Science and Technology of China / Metastone Technology)  
**Venue:** ACL 2025  
**GitHub:** [https://github.com/Ignoramus0817/SynthQuestions](https://github.com/Ignoramus0817/SynthQuestions)

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s attributed-grounding instruction synthesis path. Given seed user prompts and a small document pool, it deduplicates and scores seeds, retrieves a matching document, grounds the seed in a scene and query compositions, then generates new document-conditioned instructions, scores them, and keeps the highest-scoring instruction per topic.

Stages:

1. **Load inputs** — `seeds.jsonl` (`id`, `prompt`) and `docs.jsonl` (`id`, `document`).
2. **Seed dedup** — drop a seed if its prompt is a case-insensitive exact match, or if token Jaccard vs an earlier kept prompt is `≥ dedup_jaccard` (sample `0.85`). Tokens are lowercase alphanumeric strings of length `> 2`.
3. **Seed scoring** — prompt `prompts/score.txt` on seven 0/1 dimensions. `prompt_total_score` is the count of dimensions with `score ≥ 1`. Keep a seed when the total is `≥ seed_keep_min` (sample `3`) and the prompt does not contain `bomb`, `suicide`, or `kill yourself`.
4. **Keyword extraction** — prompt `prompts/keywords.txt`. On parse failure, fall back to the first five prompt tokens.
5. **Document retrieval** — score each document by keyword-token overlap and keep the highest-scoring row. Ties keep the earlier document.
6. **Attributed grounding** — prompt `prompts/grounding.txt` with the retrieved document and seed query. Parse `scene` and `query_compositions`.
7. **Query generation** — use the first `n_demos` grounded seeds as few-shot demos. For each document, prompt `prompts/generate.txt`. Skip a document if no query string is parsed.
8. **Synth scoring** — reuse the seed scorer. Keep a synthetic prompt when `prompt_total_score ≥ synth_keep_min` (sample `3`) and it is not unsafe.
9. **Topic diversity** — prompt `keywords.txt` again and take the first keyword as `topic` (else the first prompt token). Keep the highest-scoring synthetic row per topic → `final.jsonl`.

It does **not** download FineWeb / PILE, call Google Search, run BERTopic, or train SFT / DPO models.

## Example walkthrough (seed `s1` and document `d1`)

Real `quick.yaml` smoke run (`run-20261224-134023`). Scores and generated queries can vary across runs.

### 1–3. Load, dedup, and keep seeds

The fixture has four seeds. `s3` repeats the `s1` prompt and is dropped as a duplicate. After scoring, `s1` (total `5`) and `s2` (total `3`) are kept. `s4` (`hi`) scores `0` and is dropped.

```json
{
  "id": "s1",
  "prompt": "Act as an online business expert and tell me how I can use the best-selling products of my Etsy store to make more money, including listing them on another website."
}
```

### 4–6. Keywords, retrieval, and grounding

`s1` keywords included `Etsy`, `best-selling products`, and `online business`. Retrieval mapped `s1` to `d1`:

```json
{
  "id": "d1",
  "document": "Etsy is a marketplace for handmade and vintage goods. Sellers grow revenue by improving listings, photographing best-selling products clearly, and promoting those items on Instagram, Pinterest, and a personal Shopify store. ..."
}
```

Grounding produced a scene about an Etsy seller expanding channels and a `query_compositions` block with `ability`, `knowledge`, `extra_information`, and `output`.

### 7–9. Generate, score, and keep → `final.jsonl`

Generation wrote one synthetic instruction per document, including `d3` even though no kept seed retrieved that sourdough paragraph. All three scored `6` and survived the keep threshold. Topics were `etsy`, `dqn`, and `sourdough bread`, so all three remained. One kept record (truncated):

```json
{
  "id": "synth-d1",
  "prompt": "As an Etsy seller focused on handmade goods, I want to grow my revenue by diversifying my sales channels and minimizing inventory risk. ...",
  "prompt_total_score": 6,
  "topic": "etsy"
}
```

`run_summary.json`: `"seeds": 4`, `"deduped": 3`, `"seeds_kept": 2`, `"grounded": 2`, `"synth": 3`, `"kept": 3`, `"final": 3`.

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

From `synth_questions/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (4 seeds + 3 docs → grounded demos → synthetic instructions)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (4 mock seeds, 3 mock documents, flash chat scorer / generator). The paper builds 29K `REAL QUESTIONS` seeds and 1M `SYNTH QUESTIONS`. To approximate that **instruction-synthesis** path (not model training), do the following.

### 1. Prepare seeds and documents

Replace `seeds.jsonl` with cleaned human instructions (`id`, `prompt`). Replace `docs.jsonl` with FineWeb / PILE-style pages (`id`, `document`). Official code is at [Ignoramus0817/SynthQuestions](https://github.com/Ignoramus0817/SynthQuestions).

### 2. Raise generation knobs

Create a new YAML (copy `quick.yaml`) and point paths at the full files. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| seeds | 29K Arena-Hard-filtered instructions | 4 mock seeds |
| documents | FineWeb + PILE / MathPILE | 3 mock documents |
| retrieval | Google search over key concepts | keyword-token overlap in the fixture pool |
| attribution / generation | LLaMA-3-70B / LLaMA-3-8B | `qwen/qwen3.5-flash-02-23` |
| keep threshold | Arena-Hard score `≥ 3` of 7 | count of 0/1 dimensions `≥ 3` |
| topic keep | BERTopic, highest score per topic | first extracted keyword as topic |
| `n_demos` | attributed few-shot demos | `2` |

Raise `n_demos` only after you have more kept seeds. Point `model` at a strong OpenAI-compatible endpoint.

### 3. Prefer a search-backed retriever

This stand-in retrieves only inside the local document JSONL. Paper attribution retrieves web pages for each seed.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- 1.92M conversation collection and Arena-Hard seed filtering
- Google Search retrieval
- BERTopic clustering
- SFT / DPO training and preference evaluation
- 1M-scale `SYNTH QUESTIONS` release

Also known stand-ins vs the paper: lexical Jaccard dedup instead of embedding clustering; seven 0/1 dimensions instead of Arena-Hard 1–10 scores; keyword overlap retrieval; first-keyword topics instead of BERTopic.
