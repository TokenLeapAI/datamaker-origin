# select

**Paper:** SELECting over Tokens: Curating Pre-training Data at Scale via Token Classification  
**Authors:** Xin Tong, Weidong Zhang, Jiaang Li, Haibin Chen, Shilei Liu, Langming Liu, Kangtao Lv, Yujin Yuan, Wenbo Su, Bo Zheng (Future Living Lab of Alibaba)  
**Venue:** ACL 2026  
**GitHub:** none listed in the paper text

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s **SELECT** data-construction path. Given raw webpage text, it asks an LLM for deletion-only main content, aligns the refined text to the source with longest-match segments, assigns BIO labels, Viterbi-decodes those labels, and reconstructs the curated document by dropping `O` tokens.

Stages:

1. **Load** — `documents.jsonl`; snapshot to `loaded.jsonl`.
2. **Deletion-only refinement** — prompt `prompts/refine.md`. Empty `refined_text` is dropped as low-quality → `refined_raw.jsonl`.
3. **Longest-match alignment** — `lib/align.py` finds segments of length **≥** `l_min`. Cases: **Aligned** (refined text covered by source spans), **Adjusted** (adjacent gaps differ by at most `delta_max`; gaps are restored from the source), or **Unaligned** (discarded).
4. **BIO labeling** — whitespace tokens overlapping kept character spans get `B` / `I`; other tokens get `O` → `bio_labels.jsonl`.
5. **Viterbi + deletion** — decode with a BIO transition stand-in, keep `B` / `I` tokens, and write non-empty curated text → `final.jsonl`. Exported `tokens` / `labels` stay on the source page; `text` is the curated document.

It does **not** convert Qwen3-0.6B to an encoder, train SELECT, or pretrain a 1.7B language model.

## Example walkthrough (one yoga-note page)

Real `quick.yaml` smoke run (`run-20261223-222308`). Refinements can vary across runs.

### 1. Load inputs

```json
{
  "id": "page-boilerplate",
  "url": "https://example.org/yoga-note",
  "text": "Home | About | Contact | Login\nPosted 9th October 2020\nBreathing practice can change how a long workday feels. ..."
}
```

The fixture has five pages: a clean mortgage note, a boilerplate yoga note, a redirect stub, a news blurb with chrome, and a duplicated printing-history page.

### 2. Refinement

`page-redirect` returned empty main content and was dropped. The other four pages kept deletion-only bodies. For `page-boilerplate`, the LLM kept the breathing paragraph and removed nav, date, copyright, and the tracker URL.

### 3–4. Alignment + BIO

All four survivors were `aligned`. For `page-boilerplate`, tokens `Home` … `2020` were `O`, `Breathing` … `style.` were `B`/`I`, and the copyright / tracker tokens were `O`.

### 5. Viterbi → `final.jsonl`

```json
{
  "id": "page-boilerplate",
  "text": "Breathing practice can change how a long workday feels. Life can be superficial, what matters is what's on the inside! A short daily sit, even ten minutes, helps many beginners notice posture and breath without forcing a particular style.",
  "alignment_case": "aligned"
}
```

`page-clean` kept its heading and body. `run_summary.json`: `"loaded": 5`, `"refined": 4`, `"dropped_refine": 1`, `"aligned": 4`, `"unaligned": 0`, `"final": 4`.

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

From `select/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (5 fixture pages → deletion-only refine → align / BIO / Viterbi deletion)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory. If `final.jsonl` is empty, the run exits with code 1.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (5 mock pages, flash chat refiner, whitespace tokens, hand-written Viterbi transitions). The paper refines a seed corpus with DeepSeek-R1, aligns with `Lmin = 20` and `Δmax = 5`, trains an encoder-only SELECT model, and pretrains a 1.7B model on 40B refined tokens. To approximate that **BIO-label construction** path (not encoder training or pretraining), do the following.

### 1. Prepare webpage documents

Replace `documents.jsonl` with raw page rows (`id`, `text`, optional `url`). Full Common Crawl dumps are not shipped here.

### 2. Raise corpus size

Create a new YAML (copy `quick.yaml`) and point `documents` at the full file. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| refiner | DeepSeek-R1 | `qwen/qwen3.5-flash-02-23` |
| `l_min` | 20 characters | `20` |
| `delta_max` | 5 characters | `5` |
| tokenizer | model tokenizer | whitespace tokens |
| decoder | trained SELECT transition scores | fixed BIO stand-in |
| scale | seed corpus for encoder training | 5 fixture pages |

Point `model` at a strong instruction endpoint that respects deletion-only extraction.

### 3. Prefer the trained SELECT model for corpus-scale refinement

This stand-in uses LLM refinement plus alignment to **build** BIO labels. Paper inference at scale uses the trained encoder, not per-page LLM calls.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- DeepSeek-R1 seed-corpus annotation at paper scale
- Qwen3-0.6B MLM continued pretraining and SELECT encoder training
- 40B-token refinement, 1.7B pretraining, and LightEval / FineWeb-Edu scoring
- PROX-C and heuristic baseline comparisons

Also known stand-ins vs the paper: flash chat refinement; whitespace tokens; hand-written Viterbi transitions instead of a trained SELECT head.
