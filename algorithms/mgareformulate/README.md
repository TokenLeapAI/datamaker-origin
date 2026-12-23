# MGA Reformulation

**Paper:** Reformulation for Pretraining Data Augmentation  
**Authors:** Xintong Hao, Ruijie Zhu, Ge Zhang, Ke Shen, Chenggang Li  
**arXiv:** [https://arxiv.org/abs/2502.04235](https://arxiv.org/abs/2502.04235)  
**GitHub:** none (this project is built from the paper). Released corpus: [ByteDance-Seed/mga-fineweb-edu](https://huggingface.co/datasets/ByteDance-Seed/mga-fineweb-edu)

## Pipeline description

This project implements the paper’s **Massive Genre-Audience (MGA)** reformulation recipe for pretraining data augmentation. Given high-quality source documents, it asks an LLM for diverse (genre, audience) pairs, reformulates each document for each pair, keeps rewrites whose Limited Consistency score is at least 3, strips boilerplate, and writes an augmented pretraining JSONL.

Stages:

1. **Load documents** — seed JSONL with `id`, `text`, and optional `source` (`fineweb-edu-dedup`, `cosmopedia`, `python-edu`, `open-web-math`).
2. **Cap source length** — truncate each document to `max_source_chars` before prompting (stand-in for the paper’s 4096-token prompt window).
3. **Genre–audience pairs** — one LLM call returns diverse text-only genre and audience descriptions (Appendix E.2 Prompt 3).
4. **Reformulate** — rewrite the source for each pair (Prompt 2 / SLM-Base by default; Figure 14 strict and relaxed templates are selectable).
5. **Limited Consistency** — an LLM judger scores the rewrite 1–5 (Prompt 4). Keep scores ≥ `min_consistency_score` (paper: 3).
6. **Heuristic cleaning** — drop listed boilerplate lines (`Notes:`, `Please note that`, `The above is as required`, `The following is`) and texts with extremely low keyword overlap against the source.
7. **High-frequency lines** — drop lines that repeat across the kept batch, then re-check length and keyword coverage.
8. **Emit** — `mga_corpus.jsonl`, `genre_audience_pairs.jsonl`, and `rejected.jsonl` when any pair is dropped.

It does **not** train the 3.3B tool SLM, quantize weights, pretrain Llama-3 models, or run benchmarks.

## Example walkthrough (one source doc)

Below is one real path from `quick.yaml` for source `fwedu_photosynthesis`, through pair 1 (the second pair for the same document is noted at the end). Intermediate fields like `model` / `generated_at` are omitted; this quick run did not pass `--include-extra-fields`. The fixture documents were not truncated (`original_chars=689`, `truncated=False`).

### 1. Load inputs

```json
{
  "id": "fwedu_photosynthesis",
  "source": "fineweb-edu-dedup",
  "text": "Photosynthesis is the process green plants, algae, and some bacteria use to turn light energy into chemical energy stored in glucose. Inside leaf cells, chloroplasts hold chlorophyll, which absorbs blue and red light and reflects green light. During the light-dependent reactions, water molecules are split, oxygen is released, and ATP and NADPH are produced. In the Calvin cycle, carbon dioxide is fixed into sugars using that chemical energy. The overall equation is carbon dioxide plus water plus light yields glucose and oxygen. Factors that slow photosynthesis include low light, cold temperatures, and closed stomata during drought, because stomata let carbon dioxide enter the leaf."
}
```

### 2. Genre–audience pairs → `genre_audience_pairs.jsonl`

The model returned 2 of the 2 requested pairs. Pair 1:

```json
{
  "source_doc_id": "fwedu_photosynthesis",
  "pair_index": 1,
  "genre": "Interactive Science Adventure Story: A narrative-driven text that personifies chloroplasts as energetic workers in a factory, using a fast-paced, dialogue-heavy style to dramatize the light-dependent reactions and Calvin cycle as a high-stakes mission to convert light into sugar while battling environmental obstacles like drought.",
  "audience": "Curious middle school students (ages 10-14) with a basic science background who find traditional textbooks dry but are fascinated by nature and how plants 'eat' sunlight, often visualizing themselves as tiny explorers inside a leaf."
}
```

### 3. Reformulate → rewrite for pair 1

Opening of the 1728-character rewrite (SLM-Base / `reformulate_base`):

```text
"Attention, Team Chloroplast! This is Commander Green-Thumb reporting from the Leaf Command Center. We've got a Code Red mission unfolding right now: we need to turn sunlight into sugar before the sun dips below the horizon!

Grab your hard hats and energy packs, everyone! Look out the window—our solar panels are soaking up those blue and red rays like crazy. But watch out for that green light; it's bouncing off us because we're just too cool to absorb it. That's our secret camouflage!

Okay, squad, here's the plan. First stop: The Water Splitting Station! ...
...
Did you see that? We just turned invisible sunlight into solid food! From light to sugar, we did it! Great job, team! Remember, every time you take a bite of an apple or a carrot, you're tasting the work of this amazing microscopic adventure inside a leaf!"
```

### 4. Limited Consistency

```json
{
  "analysis": "The rewritten text successfully captures all core information points from the original text, including the definition of photosynthesis, the role of chloroplasts and chlorophyll (absorbing blue/red, reflecting green), the light-dependent reactions (splitting water, releasing oxygen, producing ATP/NADPH), the Calvin cycle (fixing CO2 into glucose), the overall equation, and limiting factors like drought and stomata closure. The content is creatively reimagined as a military/sci-fi mission but remains faithful to the scientific facts without distortion or omission of key concepts.",
  "score": 5
}
```

Score 5 is kept (`min_consistency_score` is 3).

### 5. Heuristic cleaning and corpus row → `mga_corpus.jsonl`

Boilerplate lines removed: 0. Keyword coverage: 0.4286. The text is unchanged and written as:

```json
{
  "id": "fwedu_photosynthesis-p1",
  "source_doc_id": "fwedu_photosynthesis",
  "source": "fineweb-edu-dedup",
  "pair_index": 1,
  "genre": "Interactive Science Adventure Story: ...",
  "audience": "Curious middle school students (ages 10-14) ...",
  "text": "\"Attention, Team Chloroplast! ...\"",
  "consistency_score": 5,
  "keyword_coverage": 0.4286
}
```

Pair 2 for the same document (gardening troubleshooting guide for adult non-scientists) was also kept: `fwedu_photosynthesis-p2`, score 5, keyword coverage 0.3878. Across the three fixture documents the quick run wrote 6 pairs, kept 6, rejected 0, and found 0 high-frequency lines (`min_docs=2`, `min_fraction=0.5`). `rejected.jsonl` was not written.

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

From `mgareformulate/`, the sample config writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (3 short passages, 2 pairs each)
python3 run.py --config io_data/config/quick.yaml

# Include judger analysis, model id, timestamp, and prompt name on corpus rows
python3 run.py --config io_data/config/quick.yaml --include-extra-fields

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--include-extra-fields`** — `consistency_analysis`, `model`, `generated_at`, and `reformulation_prompt` on corpus rows
- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

A failed model call or unparseable reply is retried once. A second failure is logged and that document or pair is skipped. Scores below the threshold and heuristic-cleaning rejects go to `rejected.jsonl` and do not count as generation failures. Exit code is 1 when nothing is kept or any generation failure occurred.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (3 short passages, 2 pairs each, flash chat model). The paper expands fineweb-edu-dedup from about **195B** tokens to about **770B** tokens (~3.9×) at 5 pairs per document. To approximate that **data-generation** pipeline (not tool-SLM training or pretraining), do the following.

### 1. Prepare full source documents

Paper sources are SmolLM-Corpus subsources. The expanded set is `fineweb-edu-dedup`; the other subsources are `cosmopedia`, `python-edu`, and `open-web-math`. Convert documents to the seed JSONL schema (`id`, `text`, optional `source`). This repo only ships `documents.jsonl` (3 passages) under `io_data/input_data/`.

### 2. Raise generation budgets

Create a new YAML (copy `quick.yaml`) and point `documents` at the full corpus. Paper settings vs the sample:

| Knob | Paper | Sample `quick.yaml` |
| --- | --- | --- |
| Documents | SmolLM-Corpus / fineweb-edu-dedup | 3 short JSONL passages |
| `pairs_per_document` | 5 | 2 |
| Generator | 3.3B MoE tool SLM (W8A8) | `qwen/qwen3.5-flash-02-23` |
| Labeler and judger | Larger LLM (one model for both) | same chat model |
| `min_consistency_score` | ≥ 3 | 3 |
| `prompt_reformulate` | SLM-Base (Prompt 2) | `reformulate_base` |
| `min_keyword_coverage` | “extremely low” (number not given) | 0.08 |
| `max_source_chars` | 4096-token prompt/response cap | 12000 characters |
| `genre_max_tokens` / `reformulate_max_tokens` / `judge_max_tokens` | 4096-token response cap | 1024 |
| High-frequency lines | mined on the full synthetic corpus | lines in ≥2 docs and ≥50% of this batch |
| `workers` | large GPU fleets | 1 |

Set `prompt_reformulate` to `reformulate_strict` or `reformulate_relaxed` only for the Figure 14 ablations. The released MGACorpus recipe uses the base prompt. Temperature is not published; the sample uses 0.7 for generation and 0.0 for the judger.

### 3. Use paper-scale generators

The paper splits roles:

- **Labeler and judger:** a larger LLM
- **Reformulator:** a trained 3.3B MoE tool SLM (W8A8), trained on 15,000 pair samples and 35,000 reformulations

This code has a single config `model` for all LLM stages. For a closer run, point `OPENAI_BASE_URL` / `model` at a strong OpenAI-compatible endpoint (OpenRouter or local vLLM) and raise `workers`. A separate tool-SLM checkpoint is out of scope here.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Tool SLM training (3.3B MoE, 3 epochs, cosine LR, sequence length 8192)
- W8A8 quantization and the synthesis jobs that produced the 770B-token corpus
- Pretraining (Llama-3 134M–13B, Warmup-Stable-Decay, data-recipe mixing)
- LightEval / LM-Harness benchmarks and embedding analysis
- Downloading FineWeb, FineWeb-Edu, or SmolLM-Corpus

Also known stand-ins vs the paper: keyword coverage is a content-token overlap ratio (the formula is not in the paper); high-frequency boilerplate beyond the four printed prefixes is mined on this run’s batch, not on 770B tokens; `max_source_chars` is a character stand-in for the 4096-token cap; one chat model fills the labeler, reformulator, and judger roles.
