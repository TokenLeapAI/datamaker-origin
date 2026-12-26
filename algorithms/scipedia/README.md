# scipedia

**Paper:** SciPedia: Unlocking the Value of Scientific Data for Pre-training  
**Authors:** Yiwei Qin, Zhen Huang, Tiantian Mi, Weiye Si, Qipeng Guo, Siyuan Feng, Pengfei Liu (Shanghai Innovation Institute / Shanghai Jiao Tong University / Fudan University / GAIR)  
**Venue:** ACL 2026  
**GitHub:** [https://github.com/GAIR-NLP/Data-Darwinism](https://github.com/GAIR-NLP/Data-Darwinism)

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s **SciPedia** curation path. Given scientific documents plus a tiny benchmark holdout, it URL/MinHash-deduplicates, applies size / category / garbled / language filters, classifies discipline and book vs paper, LLM-cleans chunks, pedagogically rewrites papers, checks rewrite fidelity, and drops 20-gram benchmark overlaps.

Stages:

1. **Load** — `documents.jsonl` and `benchmarks.jsonl`; snapshot documents to `loaded.jsonl`.
2. **URL + MinHash dedup** — drop repeated URLs, then MinHash-LSH near-duplicates (`minhash_bands` × `minhash_rows` hashes) → `dedup_kept.jsonl`.
3. **Basic filters** — drop UTF-8 size `< min_bytes`, non-educational category / ad markers, garbled ratio `> garbled_threshold`, or English letter ratio `< 0.8` → `filtered.jsonl`.
4. **Classify** — use metadata `discipline` / `kind` when present; otherwise prompt `prompts/discipline.md` and `prompts/kind.md`. Unknown kind falls back to `paper` → `classified.jsonl`.
5. **Content cleaning** — chunk by `clean_chunk_chars` and prompt `prompts/clean.md` → `cleaned.jsonl`. Empty cleans are dropped.
6. **Pedagogical augmentation** — books keep cleaned text. Papers are rewritten chunk-wise with `prompts/augment.md` → `augmented.jsonl`.
7. **Fidelity check** — prompt `prompts/fidelity.md` on paper rewrites. Keep if the score is missing or **≥** `fidelity_threshold`.
8. **20-gram decontamination** — concatenate `cleaned_text` with the final `text` and drop a document if that string shares a 20-gram with `benchmarks.jsonl` → `final.jsonl`.

It does **not** OCR PDFs, download SciPedia-Raw (601B tokens) or processed SciPedia (900B tokens), or train models from scratch.

## Example walkthrough (one physics book and one contaminated paper)

Real `quick.yaml` smoke run (`run-20261223-221313`). Cleaning, rewrites, and fidelity scores can vary across runs.

### 1. Load inputs

```json
{
  "id": "book_newton",
  "url": "https://example.edu/book/newton",
  "kind": "book",
  "category": "educational",
  "discipline": "physics",
  "text": "Journal of Undergraduate Physics  |  Page 12\nChapter 3  Newton's Second Law\n\nNew-ton's second law states that the net force on an object equals its mass times its acceleration, F = m a. ..."
}
```

The fixture has 9 documents, including a near-duplicate paper, an advertisement, a garbled scan, French notes, a tiny fragment, and one benchmark-contaminated paper.

### 2–3. Dedup + filters

MinHash dropped `paper_hyper_dup`. Filters dropped `ad_lab` (size + category), `garbled_scan` (garbled + language), `french_notes` (language), and `tiny_frag` (size). Four documents survived: `book_newton`, `paper_hyper`, `paper_contam`, `notes_plain`.

### 4–7. Classify, clean, rewrite, fidelity

`notes_plain` had no `kind` / `discipline` metadata and was labeled book / mathematics by the LLM. Cleaning removed headers, references, and hyphenation. `paper_hyper` and `paper_contam` were rewritten; both fidelity scores were `9.0`.

### 8. Decontam → `final.jsonl`

`paper_contam` was rewritten, but decontam still scanned `cleaned_text`, which kept the benchmark lemma. The 20-gram hit dropped the row. Three documents remained:

```json
{
  "id": "book_newton",
  "kind": "book",
  "discipline": "physics",
  "stage": "cleaned",
  "text": "Chapter 3 Newton's Second Law\n\nNewton's second law states that the net force on an object equals its mass times its acceleration, F = ma. ..."
}
```

`paper_hyper` was exported as `stage: augmented`. `run_summary.json`: `"n_loaded": 9`, `"n_dedup": 8`, `"n_filtered": 4`, `"n_cleaned": 4`, `"n_final": 3`.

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

From `scipedia/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (9 fixture docs → dedup / filters → clean → rewrite papers → 20-gram decontam)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory. The runner returns 0 even if every document is dropped.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (9 mock documents, `min_bytes: 400`, flash chat cleaner / rewriter). The paper aggregates SciPedia-Raw (601B OCR tokens), OCRs scanned PDFs with olmOCR, MinHash-deduplicates, filters files smaller than 8KB, cleans with GPT-OSS-120B, and pedagogically rewrites papers with Qwen3-235B-A22B-Instruct, producing processed SciPedia (~900B tokens). To approximate that **curation** path (not pretraining or SciPedia-Eval), do the following.

### 1. Prepare scientific documents and eval holdouts

Replace `documents.jsonl` with rows (`id`, `url`, `text`, optional `kind` / `category` / `discipline`). Replace `benchmarks.jsonl` with problem-solution strings used for 20-gram decontamination. Full arXiv / PMC / S2ORC dumps are not shipped here. Official artifacts are at [GAIR-NLP/Data-Darwinism](https://github.com/GAIR-NLP/Data-Darwinism).

### 2. Raise filter and rewrite coverage

Create a new YAML (copy `quick.yaml`) and point paths at the full files. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| corpus | SciPedia-Raw 601B tokens → processed SciPedia ~900B tokens | 9 mock documents |
| size filter | discard `< 8KB` | `min_bytes: 400` |
| garbled | drop `> 50%` garbled | `garbled_threshold: 0.50` |
| language | English via fast-langdetect | English-letter ratio `≥ 0.8` |
| cleaner | GPT-OSS-120B, 1,024-char chunks | flash chat, `clean_chunk_chars: 1024` |
| rewriter | Qwen3-235B-A22B-Instruct, papers only | flash chat, `augment_chunk_chars: 800` |
| fidelity | 10-point LLM checklist on a sample | per-paper LLM score `≥ 7.0` |
| MinHash | `(nb, nh) = (14, 8)` | same |

Raise `min_bytes` toward 8KB for paper-like filtering. Point `model` at a strong science-capable endpoint.

### 3. Prefer PDF OCR upstream

This stand-in starts from already-extracted text. Paper acquisition includes PDF OCR.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- PDF acquisition and olmOCR
- SciPedia-Raw (601B) and processed SciPedia (~900B) construction
- From-scratch model training and SciPedia-Eval
- Recipe ablations over cleaning vs augmentation

Also known stand-ins vs the paper: extracted-text fixtures; 400-byte smoke size floor; flash chat cleaning and rewriting.
