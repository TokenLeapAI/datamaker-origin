# cqf_pitfalls

**Paper:** Is a Document Educational or Just Wikipedia-Style? — Pitfalls of Classifier-Based Quality Filtering  
**Authors:** Mateusz Klimaszewski, Piotr Andruszkiewicz (Warsaw University of Technology / IDEAS Research Institute)  
**Venue:** ACL 2026 (Short Papers)  
**GitHub:** [https://github.com/mklimasz/cqf-pitfalls](https://github.com/mklimasz/cqf-pitfalls)

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s **Wikipedia-style CQF audit**. Given web documents, it drops overlong pages, rephrases survivors in Wikipedia style, checks a token-count margin, scores raw / rephrased / formatting-stripped text with the FineWeb-Edu additive rubric, and flags threshold reversals.

Stages:

1. **Load + length filter** — `documents.jsonl`; drop rows with word count **≥** `max_words` → `length_dropped.jsonl`.
2. **Wikipedia-style rephrase** — prompt `prompts/rephrase.md`. Length delta is whitespace word count, stored as `token_delta_ratio`. If that ratio is **>** `token_margin`, retry once with a hardcoded “within 10%” reminder and keep the closer rewrite → `rephrased.jsonl`.
3. **Margin + formatting strip** — record whether the rewrite stayed within `token_margin`. Out-of-margin rewrites are kept and flagged. Strip Markdown-like formatting from the wiki text → `stripped.jsonl`.
4. **Educational scoring** — prompt `prompts/score.md` on the first `score_chars` of raw, wiki, and formatting-stripped wiki text. Parse integer scores 0–5 → `scores.jsonl`.
5. **Threshold reversals** — a reversal at threshold `T` is `raw_score < T ≤ wiki_score`. Write the audit to `final.jsonl`.

It does **not** load FineWeb-Edu / NemoCurator classifiers, sample 100k FineWeb pages, or run the human annotation study.

## Example walkthrough (one CS-unplugged activity page)

Real `quick.yaml` smoke run (`run-20261223-222748`). Rephrases and scores can vary across runs.

### 1. Load inputs

```json
{
  "id": "edu-binary",
  "url": "https://example.edu/binary-activity",
  "text": "Teach your students how to encrypt and decrypt binary messages as well as understand binary code. ..."
}
```

The fixture has four pages: a classroom binary activity, a tea review, a haiku comment thread, and a 10,001-word dummy page.

### 2–3. Length, rephrase, margin

`too-long` was dropped (`word_count: 10001`). The other three pages were rewritten. `tea-review` finished with `token_delta_ratio` `0.110`, outside `token_margin: 0.10`. `edu-binary` stayed inside the margin (`0.047`).

### 4–5. Scores and reversals → `final.jsonl`

`edu-binary` scored raw `2` and wiki `3`, so threshold 3 reversed: the rewrite would be kept while the raw page would be dropped.

```json
{
  "id": "edu-binary",
  "domain": "Jobs_and_Education",
  "raw_score": 2,
  "wiki_score": 3,
  "reversal_t3": true,
  "reversal_t4": false
}
```

`tea-review` scored `0` / `0`. `haiku-thread` scored raw `2` and wiki `1`. `run_summary.json`: `"loaded": 4`, `"length_kept": 3`, `"length_dropped": 1`, `"final": 3`, `"reversals_t3": 1`.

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

From `cqf_pitfalls/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (4 fixture pages → length filter → wiki rephrase → educational scores → reversal flags)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory. If `final.jsonl` is empty, the run exits with code 1.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (4 mock pages, flash chat rephraser / scorer, keyword domains). The paper samples 100,000 FineWeb pages, rephrases with Qwen2.5-72B-Instruct, and scores with FineWeb-Edu and two NemoCurator CQF models. To approximate that **audit** path (not classifier training), do the following.

### 1. Prepare web documents

Replace `documents.jsonl` with page rows (`id`, `text`, optional `url`). Full FineWeb dumps are not shipped here. Official code is at [mklimasz/cqf-pitfalls](https://github.com/mklimasz/cqf-pitfalls).

### 2. Raise sample size

Create a new YAML (copy `quick.yaml`) and point `documents` at the full file. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| corpus | 100k FineWeb pages | 4 mock pages |
| rephraser | Qwen2.5-72B-Instruct, 10% token margin | flash chat, `token_margin: 0.10` |
| scorer | FineWeb-Edu / NemoCurator CQF models | flash chat FineWeb-Edu prompt |
| thresholds | 3 and 4 | `threshold_low: 3`, `threshold_high: 4` |
| domain labels | Nvidia 26-way domain classifier | keyword stand-in |
| length cap | CQF models score a 512-token window; this stand-in drops pages with ≥ `max_words` whitespace words | `max_words: 10000` |

Point `model` at a strong rewrite / judge endpoint. For paper-faithful scoring, run the released CQF models on the exported `text` / `wiki_text` columns.

### 3. Prefer the released CQF classifiers

The smoke scorer is an LLM stand-in for the FineWeb-Edu additive prompt. Paper numbers come from the trained classifier scores.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- 100k FineWeb sampling and CQF model inference
- 26-domain FineWeb-Edu sensitivity analysis
- Human re-annotation of 100 pages
- Formatting-ablation analysis at paper scale

Also known stand-ins vs the paper: flash chat rephrasing and scoring; keyword domains; four fixture pages instead of FineWeb.
