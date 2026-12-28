# hss_synth

**Paper:** HSS-Synth: Humanities and Social Sciences Data Synthesis for LLMs  
**Authors:** Ru Peng, Tianyu Zhao, Xijun Gu, Zhiting Fan, Haokai Xu, Jinyang Zhang, Yawen Zeng, Yihong Zhuang, Kexin Yang, Junyang Lin, Dayiheng Liu, Junbo Zhao (Zhejiang University / Ant Group / Peking University / Qwen Team)  
**Venue:** ACL 2026 (Findings)  
**arXiv:** [https://arxiv.org/abs/2607.27379](https://arxiv.org/abs/2607.27379)  
**GitHub:** [https://github.com/pengr/HSS-Synth](https://github.com/pengr/HSS-Synth)

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s **HSS-Synth** instruction-data path. Given web-style documents, it samples allowed sources, applies heuristic and near-duplicate filters, keeps 14 HSS domains, scores expert rubrics, refines and judges seed text, backtranslates a persona-plus-instruction pair, checks reverse-answer alignment, and writes teacher-forced SFT rows.

Stages:

1. **Load and sample sources** — keep `books` / `arxiv` / `wikipedia`; drop `github` / `stackexchange`; optionally subsample `c4` / `commoncrawl`.
2. **Heuristic filter and dedup** — strip crawl chrome, apply length / English / quality heuristics, and drop near-duplicates at `near_dup_threshold`.
3. **Domain classification** — LLM assigns a domain; keep the 14 HSS fields.
4. **Quality rating and seed filter** — 12 rubric scores; readability must be 5, applicability ≥ 4, human-touch ≥ 3, and the weighted score ≥ `min_weighted_score`.
5. **Refine and judge** — LLM rewrites the seed; keep rows whose judge score is ≥ `judge_threshold`.
6. **Instruction backtranslation and QA check** — LLM writes instruction + persona; a reverse answer is generated and checked, with one retry.
7. **Teacher-forced answering** — generate the final response from persona, instruction, and seed document.

It does **not** download SlimPajama, run local Qwen3-30B, or train models.

## Example walkthrough (one history document)

Real `quick.yaml` smoke run (`run-20261224-183439`). LLM labels and generations can vary across runs.

### 1–2. Sample and filter

The fixture has 5 documents. `gh-code` was dropped as `github`. After crawl-line stripping, `wiki-haiti` and `book-attach` passed heuristics. `wiki-haiti-dup` was a near-duplicate of `wiki-haiti` (Jaccard 1.00). `cc-short` failed the length filter (`3` tokens).

### 3–5. Domain, quality, refine → `seed_docs.jsonl`

`wiki-haiti` was labeled `History` (confidence 5) with weighted score `57.0` and genre `Historical Essay / Academic Summary`. `book-attach` was `Psychology` with score `50.5`. Both passed the refinement judge.

### 6–7. Backtranslate and answer → `final.jsonl`

Both seeds passed the QA check on the first attempt. One kept row, with long fields shortened:

```json
{
  "doc_id": "wiki-haiti",
  "domain": "History",
  "genre": "Historical Essay / Academic Summary",
  "persona": "You are a historian dedicated to presenting a nuanced, balanced view of the Haitian Revolution ...",
  "instruction": "Write a historical essay in the genre of an academic summary focusing on the Haitian Revolution. ...",
  "response": "The Haitian Revolution, commencing in 1791 within the French colony of Saint-Domingue, was not a singular miraculous event ..."
}
```

`run_summary.json`: `"loaded": 5`, `"sampled": 4`, `"heuristic": 2`, `"hss": 2`, `"seeds": 2`, `"aligned": 2`, `"final": 2`.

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

From `hss_synth/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (5 fixture docs → sample / filter → HSS seeds → instruction pairs)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory. If `final.jsonl` is empty, the run exits with code 1.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (5 mock documents, flash chat model). The paper starts from SlimPajama / web corpora and produces 237k SFT samples with Qwen3-30B-A3B. To approximate that **synthesis** path (not training), do the following.

### 1. Prepare source documents

Replace `docs.jsonl` with web rows (`doc_id`, `source`, `text`). Full SlimPajama / FineWeb dumps are not shipped here. Official code is at [pengr/HSS-Synth](https://github.com/pengr/HSS-Synth).

### 2. Raise curation knobs

Create a new YAML (copy `quick.yaml`) and point `docs` at the full file. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| corpus | SlimPajama, 627B tokens | 5 mock documents |
| preprocess | FineWeb / Gopher / C4 filters, MinHash | length, ASCII-English, repeated-line, symbol-ratio, Jaccard near-dup |
| generator | Qwen3-30B-A3B, temperature 0.6 | `qwen/qwen3.5-flash-02-23` |
| seed thresholds | readability 5, applicability 4, human touch 3, weighted ≥ 45 | same thresholds |
| output | 237,340 instruction pairs | 2 smoke pairs |

Keep the paper seed thresholds. Point `model` at a strong OpenAI-compatible endpoint. Lower `crawler_sample_rate` if crawl sources dominate.

### 3. Prefer a strong synthesis endpoint

Point `OPENAI_BASE_URL` / `model` at OpenRouter or a local vLLM OpenAI-compatible server.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- SlimPajama / FineWeb download, datatrove MinHash, and multi-round simplification
- SFT / DPO training and the 16-benchmark evaluation suite

Also known stand-ins vs the paper: flash chat model; lightweight heuristics instead of FineWeb/MinHash; a 5-document smoke mix that includes droppable GitHub, near-duplicate, and short crawl rows.
