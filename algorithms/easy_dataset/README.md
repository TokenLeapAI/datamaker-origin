# Easy Dataset

**Paper:** Easy Dataset: A Unified and Extensible Framework for Synthesizing LLM Fine-Tuning Data from Unstructured Documents  
**Authors:** Ziyang Miao, Qiyu Sun, Jingyuan Wang, Yuchen Gong, Yaowei Zheng, Shiqi Li, Richong Zhang (Beihang University)  
**arXiv:** [https://arxiv.org/abs/2507.04009](https://arxiv.org/abs/2507.04009)  
**GitHub:** [https://github.com/ConardLi/easy-dataset](https://github.com/ConardLi/easy-dataset)

## Pipeline description

This project implements the paper’s **Easy Dataset** data-curation / synthesis recipe (minimal quick run). Optionally convert DOCX or PDF into extracted document JSONL, then hybrid-chunk each document, optionally synthesize Genre–Audience (GA) personas, generate questions and knowledge-enhanced answers (naive or persona-conditioned), optionally synthesize / optimize chain-of-thought, and export QA / Alpaca / ShareGPT JSONL. An optional LLM-as-judge eval path scores held-out short-answer / open-ended items.

Stages:

1. **Optional DOCX / PDF parse** — Mammoth DOCX → Markdown (`parse_docx.py`) or PDF → text/Markdown via pypdf / optional MinerU (`parse_pdf.py`).
2. **Load documents** — extracted texts (`id`, `text`) from parse output or a hand-written JSONL fixture.
3. **Hybrid chunking** — line-break coarse split → delimiter recursion → short-chunk merge under min/max length.
4. **Persona synthesis** (persona mode) — LLM Genre–Audience pairs per document (MGA-adapted).
5. **Question generation** — LLM questions per (chunk[, ga]), with stochastic question-mark dropout.
6. **Answer generation** — knowledge-enhanced answers (naive or persona-conditioned).
7. **CoT post-process** — prefer native model reasoning → optional synthesize → optional optimize.
8. **Export** — `qa` / Alpaca / ShareGPT JSONL under a timestamped run dir.
9. **Optional LLM-as-judge eval** — `short_answer` / `open_ended` scoring (`judge_only` or `answer_and_judge`).

It does **not** run the GUI, MinerU VLM tiers (`standard`/`advanced`), domain label trees, MC/true-false rule scoring, or LlamaFactory training. Optional PDF OCR/layout uses MinerU **basic** (or **flash**) only.

## Example walkthrough (one source doc)

Below is one real path from `quick.yaml` for source `doc_asu_2023_09`, through stages 2–8 (persona mode; DOCX/PDF parse omitted). Intermediate fields like `model` / `generated_at` are omitted for brevity; CoT text is truncated.

### 1. Load documents

```json
{
  "id": "doc_asu_2023_09",
  "text": "Accounting Standards Update (ASU) 2023-09 Improves Income Tax Disclosures.\n\nIn December 2023, the Financial Accounting Standards Board (FASB) issued ASU 2023-09, Income Taxes (Topic 740): Improvements to Income Tax Disclosures. The update is intended to enhance the transparency of income tax disclosures by requiring additional detail in the rate reconciliation and greater disaggregation of income taxes paid. ..."
}
```

### 2. Hybrid chunking → `chunks.jsonl`

```json
{
  "id": "doc_asu_2023_09__chunk_0",
  "doc_id": "doc_asu_2023_09",
  "index": 0,
  "content": "Accounting Standards Update (ASU) 2023-09 Improves Income Tax Disclosures.\n\nIn December 2023, the Financial Accounting Standards Board (FASB) issued ASU 2023-09, Income Taxes (Topic 740): Improvements to Income Tax Disclosures. The update is intended to enhance the transparency of income tax disclosures by requiring additional detail in the rate reconciliation and greater disaggregation of income taxes paid.",
  "size": 411
}
```

### 3. Persona synthesis → `ga_pairs.jsonl`

```json
{
  "id": "doc_asu_2023_09__ga_0",
  "doc_id": "doc_asu_2023_09",
  "index": 0,
  "genre_title": "Regulatory Compliance Briefing",
  "genre_description": "This format utilizes a formal, authoritative tone with precise legal terminology...",
  "audience_title": "Financial Reporting Professionals",
  "audience_description": "These are mid-to-senior level accountants and auditors with extensive knowledge of GAAP..."
}
```

### 4–6. Question + answer + CoT → `qa.jsonl`

```json
{
  "id": "doc_asu_2023_09__chunk_0__doc_asu_2023_09__ga_0__q0",
  "doc_id": "doc_asu_2023_09",
  "chunk_id": "doc_asu_2023_09__chunk_0",
  "question": "What specific disclosure improvements regarding the rate reconciliation does ASU 2023-09 mandate for income tax reporting",
  "answer": "ASU 2023-09 mandates enhanced transparency in income tax reporting by requiring additional detail within the rate reconciliation...",
  "synthesis_mode": "persona",
  "ga_pair_id": "doc_asu_2023_09__ga_0",
  "genre_title": "Regulatory Compliance Briefing",
  "audience_title": "Financial Reporting Professionals",
  "question_index": 0,
  "cot": "First, I need to clarify the core intent of this inquiry... Finally, synthesizing these points, the mandate appears to be a two-fold enhancement...",
  "cot_source": "optimized"
}
```

### 7. Export → `alpaca.jsonl` / `sharegpt.jsonl`

Alpaca (`output` wraps CoT in `<think>` when present):

```json
{
  "instruction": "What specific disclosure improvements regarding the rate reconciliation does ASU 2023-09 mandate for income tax reporting",
  "input": "",
  "output": "<think>\nFirst, I need to clarify the core intent...\n</think>\nASU 2023-09 mandates enhanced transparency..."
}
```

## Prerequisites

- Python 3.10+
- An OpenAI-compatible API key ([OpenRouter](https://openrouter.ai/) by default; also OpenAI, vLLM, etc.)

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here
# Default base URL is OpenRouter; override for other OpenAI-compatible endpoints
# export OPENAI_BASE_URL=https://api.openai.com/v1
```

Optional MinerU PDF OCR/layout (`backend=mineru`, tiers `basic`/`flash`) needs **Python ≥3.11** and a separate install:

```bash
python3.12 -m venv .venv-mineru && source .venv-mineru/bin/activate
pip install "mineru>=4.0,<5" pyyaml pypdf
mineru-kit models download --tier basic
```

## Run

From `easy_dataset/`, pick a sample config. Parse runs write under `io_data/output_data/parse-<timestamp>/`; synthesis under `run-<timestamp>/`; judge under `eval-<timestamp>/`.

```bash
# Optional: DOCX → Markdown documents JSONL (place .docx under io_data/input_data/docx/)
python3 parse_docx.py --config io_data/config/parse_docx_quick.yaml

# Optional: PDF → text/Markdown (pypdf; place .pdf under io_data/input_data/pdf/)
python3 parse_pdf.py --config io_data/config/parse_pdf_quick.yaml

# Optional: PDF via MinerU basic (separate venv as above)
python parse_pdf.py --config io_data/config/parse_pdf_mineru_quick.yaml

# Tiny smoke test (1 short financial fixture, persona mode)
python3 run.py --config io_data/config/quick.yaml

# Include provenance fields (model, generated_at, chunk_content)
python3 run.py --config io_data/config/quick.yaml --include-extra-fields

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io

# LLM-as-judge eval (fixture answers scored in judge_only mode)
python3 eval_judge.py --config io_data/config/eval_quick.yaml
python3 eval_judge.py --config io_data/config/eval_quick.yaml --print-llm-io
```

To chain after DOCX or PDF parse, point `documents` in a synthesis YAML at the parse run’s `documents.jsonl`.

- **`--include-extra-fields`** — provenance fields in synthesis output (or `judge_raw` in eval)
- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory. Inside a run dir, existing QA / eval `id` values are skipped.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample configs above are **smoke fixtures** (1 short ASU excerpt, 2 chunks, 2 GA pairs, 2 questions/chunk, 3 eval items). The paper’s data-generation pipeline scales to multi-document financial corpora with larger chunk budgets and ~100 domain eval questions. To approximate that **data-generation** pipeline (not GUI review or LlamaFactory fine-tuning), do the following.

### 1. Prepare full source documents

Convert domain documents to the seed JSONL schema (`id`, `text`). Paper experiments use financial reports after document parsing. This repo ships a short ASU 2023-09 JSONL fixture under `io_data/input_data/`; place your own `.docx` / `.pdf` under `io_data/input_data/docx/` or `pdf/` and run `parse_docx.py` / `parse_pdf.py`, or write extracted text into JSONL by hand.

### 2. Raise chunking and synthesis budgets

Create a new YAML (copy `quick.yaml`) and point `documents` / outputs at the full paths. Paper / upstream settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| documents | 5 financial reports | 1 fixture |
| chunk min / max | ~1500 / 2000 | 180 / 360 |
| `max_chunks` | all | 2 |
| GA pairs / doc | 5 | 2 |
| questions / chunk | `len / questionGenerationLength` | 2 |
| `synthesis_mode` | naive or persona | `persona` |
| `cot_synthesis` / `cot_optimize` | optional | `true` / `true` |
| `workers` | concurrent tasks | raise above `1` for throughput |

### 3. Use paper-scale generators

Paper experiments use publicly available LLMs for synthesis and DeepSeek-V3 for judge-style eval. Point `model` / `judge_model` / `answer_model` at strong OpenAI-compatible endpoints and raise `workers` for throughput.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- End-to-end GUI / human-in-the-loop visual editors
- MinerU VLM tiers (`standard` / `advanced`) and full adaptive multi-parser routing
- Domain label trees / `addLabel` tagging UI
- LlamaFactory config emission and model training
- Objective MC / true-false rule scoring and full eval-set generation UI

Also known stand-ins vs the paper: hybrid chunking follows the split/merge description without LangChain / full markdown TOC summarization; judge uses upstream 0–1 short/open rubrics (not Appendix A’s 0–5 `correctness` JSON).
