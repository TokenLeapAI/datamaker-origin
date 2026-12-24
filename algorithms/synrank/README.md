# synrank

**Paper:** How Can Synthetic Data Improve Multilingual Language Model Pretraining? A Data Quality Perspective  
**Authors:** Tongyao Zhu, Qian Liu, Chang Ma, Jinghan Zhang, Longxu Dou, Junxian He, Shiqi Chen (NUS / Sea AI Lab / CityU / HKU / HKUST)  
**Venue:** ACL 2026  
**GitHub:** [https://github.com/shiqi-chen17/mulsyn](https://github.com/shiqi-chen17/mulsyn)

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s **SynTrans + SynRank** path. Given knowledge-rich English seeds and a noisy target-language corpus, it translates the English docs, trains a quality ranker with synthetic text as positives and noisy text as negatives, promotes the top real documents into the positive set, retrains, and keeps the top-scoring noisy subset.

Stages:

1. **Load** — `english.jsonl` and `noisy.jsonl`; snapshots to `loaded_english.jsonl` and `loaded_noisy.jsonl`.
2. **SynTrans** — prompt `prompts/translate.md` into `target_lang` → `syntrans.jsonl`.
3. **Round-0 training set** — translated docs as label `1`, every noisy doc as label `0`, truncated to `max_tokens_doc` → `train_round0.jsonl`.
4. **Train round 0** — hashed word n-grams + logistic regression; score and rank noisy docs → `scores_round0.jsonl`.
5. **Iterative refinement** — promote the top `promote_k` noisy docs to positives; remaining noisy docs stay negative → `promoted.jsonl`, `train_round1.jsonl`. Retrain and rescore → `scores_round1.jsonl`.
6. **Rank and filter** — keep `round(len(noisy) * keep_fraction)` highest round-1 scores (at least 1) → `ranked.jsonl`, `final.jsonl`. Also write `syntrans_final.jsonl` with the translations.

It does **not** run NLLB 3.3B, FastText with Qwen embeddings, TinyLlama pretraining, or DA-QwenScore.

## Example walkthrough (one translated seed, one kept Swahili doc)

Real `quick.yaml` smoke run (`run-20261222-095240`). Translations and ranker scores can vary across runs.

### 1. Load inputs

```json
{
  "id": "en2",
  "text": "The water cycle describes how water evaporates from oceans, condenses into clouds, and returns as precipitation. Rivers carry runoff back to the sea. Understanding evaporation, condensation, and infiltration helps explain weather and freshwater supply."
}
```

The fixture has 3 English knowledge passages and 6 Swahili noisy docs: three clean encyclopedia-style rows (`sw_clean1`–`sw_clean3`) and three spam / boilerplate rows.

### 2. SynTrans → `syntrans.jsonl`

```json
{
  "id": "syntrans_en2",
  "source_id": "en2",
  "lang": "Swahili",
  "text": "Mzunguko wa maji unaelezea jinsi maji yanavyovukua kutoka baharini, kuyeyuka kuwa mawingu, na kurudi kama mvua. ...",
  "source": "syntrans",
  "model": "qwen/qwen3.5-flash-02-23"
}
```

### 3–4. Round 0 → `scores_round0.jsonl`

Positives: 3 translations. Negatives: all 6 noisy docs. After scoring, the three clean Swahili docs ranked above the spam rows. Top score: `sw_clean2` at `≈ 0.375`.

### 5. Promote + retrain → `promoted.jsonl` / `scores_round1.jsonl`

`promote_k: 1` moved `sw_clean2` into the positive set. Round-1 ranking stayed clean-above-noisy, and `sw_clean2` rose to `≈ 0.602`.

### 6. Keep top half → `final.jsonl`

`keep_fraction: 0.5` on 6 noisy docs keeps 3 rows:

```json
{
  "id": "sw_clean2",
  "text": "Mzunguko wa maji unaeleza jinsi maji yanavyovukiza kutoka baharini, kuganda kuwa mawingu, na kurudi kama mvua. Mito hubeba maji kurudi baharini. Kuelewa uvukizaji na mvua husaidia kueleza hali ya hewa.",
  "lang": "sw",
  "score": 0.6015030062003429,
  "rank": 1,
  "source": "synrank"
}
```

Kept ids: `sw_clean2`, `sw_clean3`, `sw_clean1`. The three spam rows were dropped. `run_summary.json` also lists the 3 SynTrans rows in `syntrans_final.jsonl`.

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

From `synrank/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (3 English seeds + 6 noisy Swahili docs → translate → rank → filter)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory. If `final.jsonl` or the translation set is empty, the run exits with code 1.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (3 English docs, 6 noisy Swahili docs, chat translator, sklearn ranker, `keep_fraction: 0.5`). The paper translates Cosmopedia with NLLB 3.3B (about 30M docs per language), trains FastText on 10k / 10k samples, and filters MADLAD-400 noisy corpora before TinyLlama pretraining. To approximate that **SynTrans + SynRank data** path (not pretraining or DA-QwenScore), do the following.

### 1. Prepare English seeds and a noisy target-language dump

Replace `english.jsonl` with knowledge-rich English passages (`id`, `text`), e.g. Cosmopedia-style rows. Replace `noisy.jsonl` with the target-language web dump (`id`, `lang`, `text`). Full Cosmopedia / MADLAD-400 files are not shipped here.

### 2. Raise translation and filter knobs

Create a new YAML (copy `quick.yaml`) and point paths at the full files. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| English seeds | Cosmopedia | 3 mock passages |
| translator | NLLB 3.3B | chat model `qwen/qwen3.5-flash-02-23` |
| noisy corpus | MADLAD-400-Noisy | 6 mock Swahili docs |
| ranker | FastText, 10k pos / 10k neg, max n-gram 3 | hashed n-grams + logistic regression on the tiny fixture |
| iterative refine | add top real docs to positives | `promote_k: 1` |
| keep rate | match MADLAD clean/noisy ratio (e.g. top 60% / 40% / 20%) | `keep_fraction: 0.5` |
| `target_lang` | Indonesian, Swahili, … | `Swahili` |

Raise `promote_k` and set `keep_fraction` to the retention rate you want. For a closer SynTrans match, translate with NLLB yourself and write those rows into a corpus that replaces the chat translations.

### 3. Prefer a stronger translator / ranker

Official code is at [shiqi-chen17/mulsyn](https://github.com/shiqi-chen17/mulsyn). This stand-in’s ranker is a small sklearn classifier, not FastText.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- NLLB 3.3B translation of 30M Cosmopedia docs
- FastText training with Qwen2.5-0.5B embeddings
- TinyLlama 1.1B pretraining (20B tokens; 10B for Swahili)
- DA-QwenScore (Qwen-0.5B loss / unigram count)
- XCOPA, XARC-Easy / Challenge, XHellaswag evals

Also known stand-ins vs the paper: chat translation instead of NLLB; hashed logistic ranker instead of FastText; one refinement round on a 6-doc fixture; SynTrans rows exported separately rather than mixed into a pretraining token budget.
