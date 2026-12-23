# common_corpus

**Paper:** CommonCorpus: The Largest Collection of Ethical Data for LLM Pre-Training  
**Authors:** Pierre-Carl Langlais, Pavel Chizhov, Catherine Arnett, Carlos Rosas–Hinostroza, Mattia Nee, Eliot Krzystof Jones, Irène Girard, David Mach, Anastasia Stasenko, Ivan P. Yamshchikov (PleIAs / CAIRO)  
**arXiv:** [https://arxiv.org/abs/2506.01732](https://arxiv.org/abs/2506.01732)  
**GitHub:** none for the full orchestration (Bad Data Toolbox tools are on Hugging Face; this project is built from the paper)

## Pipeline description

This project implements the paper’s **Common Corpus cleaning / curation** recipe. Given multi-collection openly licensed seed documents, it verifies rights, applies collection filters, triages and corrects OCR, segments editorial structure, replaces PII, filters toxicity, deduplicates, and writes a curated pre-training JSONL plus a reject report.

Stages:

1. **Load seeds** — documents with `id`, `text`, `collection`, `license`, `language` (+ optional rights/code metadata).
2. **Rights / license verification** — keep permissive licenses and cultural public-domain rules.
3. **Collection filters** — Open Code extension / digit-density checks; newline normalization.
4. **OCR triage** — OCRoscope-style doc score + OCRerrcr-style token error labels (heuristic stand-ins).
5. **OCR correction** — OCRonos stand-in via OpenAI-compatible chat for low-quality docs.
6. **Segmentation** — Segmentext stand-in labels (`title`, `text`, `contact`, …).
7. **PII replacement** — Presidio stand-in via regex + fictitious values.
8. **Toxicity filter** — Celadon five-dimension severity scores (LLM stand-in).
9. **Dedup** — PDF metadata hash / normalized text hash.
10. **Emit** — `curated.jsonl` + `rejects.jsonl`.

It does **not** download the ~2T-token corpus, train PleIAs models/tokenizers, or load Hugging Face Bad Data Toolbox checkpoints.

## Example walkthrough (one OCR seed)

Below is one real path from `quick.yaml` for seed `culture-ocr-001`, through OCR triage → correction (later stages omitted). Intermediate fields like `model` / `generated_at` are omitted for brevity.

### 1. Load seed

```json
{
  "id": "culture-ocr-001",
  "collection": "open_culture",
  "license": "public_domain",
  "language": "en",
  "publication_year": 1793,
  "text": "Theguaran tees offered cover death,disability,r e dundancy andunem ployment aspartof aloanprotect ion insurance policy. These types o f risk are controlled throu ghthe use o f app ropriate morta litytables,statistica lchecksonloss rat ios for thepopulation groups insure dandthrough ar e insurance program."
}
```

### 2. OCR triage → token labels + quality

```json
{
  "id": "culture-ocr-001",
  "ocr_quality": 0.7905,
  "ocr_error_token_count": 10,
  "ocr_error_rate": 0.2381,
  "needs_ocr_correction": true,
  "ocr_error_tokens": [
    {"token": "e", "index": 5, "is_error": true, "weight": 1.0, "reason": "shattered_unigram"},
    {"token": "aloanprotect", "index": 10, "is_error": true, "weight": 0.8, "reason": "fused_lowercase"}
  ]
}
```

### 3. OCR correction → cleaned text

```json
{
  "id": "culture-ocr-001",
  "ocr_correction_status": "corrected",
  "text": "The guarantees offered cover death, disability, redundancy and unemployment as part of a loan protection insurance policy. These types of risk are controlled through the use of appropriate mortality tables, statistical checks on loss ratios for the population groups insured and through an insurance program."
}
```

(Stages 6–10 segment, replace PII, score toxicity, dedup, and emit `curated.jsonl` / `rejects.jsonl`; omitted here.)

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

From `common_corpus/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (10 fixture seeds → curated + rejects)
python3 run.py --config io_data/config/quick.yaml

# Include provenance fields (model, generated_at, ocr_*, …)
python3 run.py --config io_data/config/quick.yaml --include-extra-fields

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--include-extra-fields`** — provenance fields in `curated.jsonl`
- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (10 mock seeds, flash chat model). The paper assembles ~2 trillion tokens across six open collections. To approximate that **data-curation** pipeline (not model training or evals), do the following.

### 1. Prepare full source corpora
Aggregate Open Government / Culture / Science / Code / Web / Semantic dumps with license and provenance metadata matching the seed schema in `data_docs/input_data_doc.md`.

### 2. Scale config knobs
Create a new YAML (copy `quick.yaml`) and point paths at full corpora. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| corpus size | ~2T tokens | 10 seed docs |
| `digit_density_threshold` | 0.75 | 0.75 |
| `ocr_quality_threshold` | not published | 0.85 |
| `toxicity_max_severity` | not published | 1 |
| OCR / segment / toxicity models | Llama-3-8B / DeBERTa / HF tools | `qwen/qwen3.5-flash-02-23` |
| `workers` | large cluster | 1 |

### 3. Stronger OpenAI-compatible endpoint
Point `OPENAI_BASE_URL` / `model` at OpenRouter or a local vLLM OpenAI-compatible server. Increase per-stage `*_max_tokens` if correcting long digitized pages.

### 4. Optional fidelity upgrades
Swap heuristic OCR / regex PII / LLM toxicity stand-ins for Bad Data Toolbox checkpoints / Presidio / Celadon if you accept the extra dependencies.

## Out of scope here

- Full SEC / Internet Archive / OpenAlex / Stack v2 / Wikimedia aggregation
- Training PleIAs tokenizer or 350M / 1.2B models
- MultiBLiMP / XStoryCloze / XCOPA evals
- Downloading Hugging Face Bad Data Toolbox checkpoints
