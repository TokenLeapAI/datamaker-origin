# ryze

**Paper:** Ryze: Evidence-Enriched Data Synthesis from Biomedical Papers  
**Authors:** Yeqi Huang, Yue Chen, Yanwei Ye, Guanhao Su, Luo Mai (University of Edinburgh)  
**Venue:** ACL 2026 (System Demonstrations)  
**GitHub:** [https://github.com/Chivier/Ryze](https://github.com/Chivier/Ryze)

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s **Ryze evidence-enriched data synthesis** path. Given already-extracted biomedical papers, it drops near-duplicate titles, binds figure / table evidence to captions and referring paragraphs, converts Markdown tables to HTML, runs three-pass LLM cleansing, synthesizes grounded QA, filters ungrounded or overlapping items, and adds one extra QA item for a weak category.

Stages:

1. **Load** — `documents.jsonl` and `forbidden.jsonl`; snapshot papers to `loaded.jsonl`.
2. **Layout + Markdown** — drop later papers whose title signature matches an earlier paper; keep provided layout blocks → `layout.jsonl`.
3. **Cross-reference binding** — `lib/extract.py` binds each figure / table to its caption and referring paragraphs → `bound.jsonl`.
4. **Chart / table extraction** — Markdown tables become HTML; figures without structure reuse OCR / caption text → `extracted.jsonl`.
5. **Three-pass cleansing** — prompt `prompts/cleanse.md` for hallucination, terminology repair, and cross-element consistency. Repair `V6OOE` → `V600E` even on parse fallback → `cleansed.jsonl`.
6–7. **Task-aware questions + grounded answers** — take the first `questions_per_paper` evidence elements. Prompt `prompts/questions.md` (the template asks for two questions), keep the first valid question, then prompt `prompts/answer.md`. Figures use `FigQA`; tables use `TableQA` → `qa_raw.jsonl`.
8. **Filter** — drop empty answers, duplicate questions, benchmark overlaps (`overlap_ratio ≥ 0.5`), and long answers with no 3-gram overlap against the evidence → `filter_decisions.jsonl`.
9. **Weak-category extra synthesis** — generate one extra QA item on the first figure with `weak_category` → `augmented_qa.jsonl` and `final.jsonl`.

It does **not** OCR PDFs, train BioVLM-8B, or run SFT / GRPO.

## Example walkthrough (one BRAF blot)

Real `quick.yaml` smoke run (`run-20261223-230633`). Questions, answers, and repairs can vary across runs.

### 1. Load inputs

```json
{
  "id": "pmc-braf-1",
  "title": "BRAF V600E signaling in melanoma organoids",
  "markdown": "# BRAF V600E signaling in melanoma organoids\n\nWe treated melanoma organoids with a BRAF inhibitor and measured pathway output.\n\nFigure 1. Western blot of pERK in BRAF V6OOE organoids after 24 h inhibitor treatment.\n..."
}
```

The fixture has three papers, including a near-duplicate BRAF paper, plus one LAB-Bench holdout question.

### 2–5. Dedup, bind, extract, cleanse

`pmc-braf-dup` was dropped by title signature. Two papers remained. Cleansing repaired `BRAF V6OOE` to `BRAF V600E` in the Figure 1 caption and referring paragraph. No evidence bundles were dropped.

### 6–9. QA, filter, weak-category extra → `final.jsonl`

Four main QA items passed the filter. The extra FigQA item on Figure 1 was kept, for five rows:

```json
{
  "id": "ryze-1",
  "paper_id": "pmc-braf-1",
  "element_id": "pmc-braf-1:Figure1",
  "category": "FigQA",
  "question": "Based on the Western blot in Figure 1 and the referring text, how does the level of pERK change in BRAF V600E organoids after 24 hours of inhibitor treatment compared to the DMSO control?",
  "answer": "Based on the Western blot in Figure 1 and the referring text, the level of pERK decreases significantly (to 18 percent) in BRAF V600E organoids after 24 hours of inhibitor treatment compared to the high levels observed in the DMSO control."
}
```

`run_summary.json`: `"loaded": 3`, `"papers_kept": 2`, `"elements": 4`, `"qa_raw": 4`, `"final": 5`.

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

From `ryze/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (3 fixture papers → bind evidence → cleanse → grounded QA → weak-category extra)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory. If `final.jsonl` is empty, the run exits with code 1.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (3 mock extracted papers, `questions_per_paper: 2`, flash chat cleanser / QA writer). The paper processes about 20,000 open-access PMC papers with layout detection, chart/table OCR, Qwen3 cleansing, and evidence-enriched QA before SFT / GRPO. To approximate that **data-synthesis** path (not BioVLM training or LAB-Bench evals), do the following.

### 1. Prepare extracted papers and holdouts

Replace `documents.jsonl` with paper rows (`id`, `title`, `markdown`, optional `layout`). Replace `forbidden.jsonl` with holdout questions. Full PMC PDF dumps are not shipped here. Official code is at [Chivier/Ryze](https://github.com/Chivier/Ryze).

### 2. Raise QA coverage

Create a new YAML (copy `quick.yaml`) and point paths at the full files. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| corpus | ~20k PMC papers | 3 mock extracted papers |
| layout / OCR | Surya + GLM-OCR | fixture layout and Markdown |
| cleanser | Qwen3 | `qwen/qwen3.5-flash-02-23` |
| `questions_per_paper` | paper-scale QA | `2` |
| `weak_category` | LAB-Bench weakness such as FigQA | `FigQA` |

Raise `questions_per_paper`. Point `model` at a strong science-capable endpoint. `min_text_length` is loaded from YAML but unused by the current runner.

### 3. Prefer PDF OCR upstream

This stand-in starts from Markdown, layout blocks, and OCR annotations. Paper Ryze runs layout detection and chart/table extraction on PDFs.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- PDF upload, Surya layout detection, and GLM-OCR
- 20k-paper PMC synthesis at paper scale
- BioVLM-8B SFT and GRPO
- LAB-Bench evaluation against Qwen3-VL-8B and GPT-5.2

Also known stand-ins vs the paper: extracted Markdown fixtures; flash chat cleansing and QA; one weak-category extra item; no VLM training.
