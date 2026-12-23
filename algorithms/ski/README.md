# Ski (Synthetic Knowledge Ingestion)

**Paper:** Synthetic Knowledge Ingestion: Towards Knowledge Refinement and Injection for Enhancing Large Language Models  
**Authors:** Jiaxin Zhang, Wendi Cui, Yiran Huang, Kamalika Das, Sricharan Kumar (Intuit AI Research)  
**arXiv:** [https://arxiv.org/abs/2410.09629](https://arxiv.org/abs/2410.09629)  
**GitHub:** [intuit-ai-research/knowledge-infused-ai/synthetic-knowledge-ingestion](https://github.com/intuit-ai-research/knowledge-infused-ai/tree/main/synthetic-knowledge-ingestion)

## Pipeline description

This project implements the paper’s **Ski** data-curation / synthesis recipe. Given raw knowledge documents, it splits each document into \(n\)-gram sentence windows, synthesizes fine-grained hypothetical questions and interleaved QA with an LLM, then emits Ski-format training records for the requested modes (`q`, `qc`, `qc-asm`, `qa`, `qa-asm`, `qca`, `qca-asm`).

Stages:

1. **Load documents** — raw knowledge docs (`id`, `text`).
2. **Sentence split + \(n\)-gram windows** — non-overlapping windows of \(n\) consecutive sentences (matches upstream; paper Eq. 3 writes sliding windows).
3. **Fine-grained question synthesis** — LLM generates one hypothetical question per window (`q` / `qc` / `qc-asm`).
4. **Interleaved QA generation** — LLM generates question–answer pairs per window (`qa` / `qca` / `qa-asm` / `qca-asm`).
5. **Mode formatting** — emit per-mode pair records (`q`, `qc`, `qa`, `qca`, …).
6. **Assemble augmentation** — join QC pairs into one article (`qc-asm`); union QA/QCA pairs across configured \(n\)-grams (`qa-asm`, `qca-asm`).

It does **not** download BEIR, run RAG retrieval, or fine-tune via SFT/CPT.

## Example walkthrough (one source doc)

Below is one real path from `quick.yaml` for source `doc_vivaldi`, \(n=1\), through stages 1–6. Intermediate fields like `model` / `generated_at` are omitted for brevity.

### 1. Load documents

```json
{
  "id": "doc_vivaldi",
  "text": "Antonio Lucio Vivaldi (4 March 1678 - 28 July 1741) was an Italian Baroque composer, virtuoso violinist, teacher and cleric. Born in Venice, he is recognized as one of the greatest Baroque composers, and his influence during his lifetime was widespread across Europe. He composed many instrumental concertos, for the violin and a variety of other instruments, as well as sacred choral works and more than forty operas. His best-known work is a series of violin concertos known as The Four Seasons."
}
```

### 2. \(n\)-gram windows (\(n=1\))

Four single-sentence windows (regex sentence split):

```text
Antonio Lucio Vivaldi (4 March 1678 - 28 July 1741) was an Italian Baroque composer, virtuoso violinist, teacher and cleric.
Born in Venice, he is recognized as one of the greatest Baroque composers, and his influence during his lifetime was widespread across Europe.
He composed many instrumental concertos, for the violin and a variety of other instruments, as well as sacred choral works and more than forty operas.
His best-known work is a series of violin concertos known as The Four Seasons.
```

### 3. Fine-grained questions → `ski_q.jsonl` / `ski_qc.jsonl`

```json
{
  "id": "doc_vivaldi:q:n1:0",
  "doc_id": "doc_vivaldi",
  "mode": "q",
  "ngram": 1,
  "question": "What were Antonio Lucio Vivaldi's professions?",
  "index": 0
}
```

```json
{
  "id": "doc_vivaldi:qc:n1:0",
  "doc_id": "doc_vivaldi",
  "mode": "qc",
  "ngram": 1,
  "question": "What were Antonio Lucio Vivaldi's professions?",
  "index": 0,
  "context": "Antonio Lucio Vivaldi (4 March 1678 - 28 July 1741) was an Italian Baroque composer, virtuoso violinist, teacher and cleric."
}
```

### 4. Interleaved QA → `ski_qa.jsonl` / `ski_qca.jsonl`

```json
{
  "id": "doc_vivaldi:qa:n1:0",
  "doc_id": "doc_vivaldi",
  "mode": "qa",
  "ngram": 1,
  "question": "What was Antonio Lucio Vivaldi's profession?",
  "index": 0,
  "answer": "He was an Italian Baroque composer, virtuoso violinist, teacher and cleric."
}
```

```json
{
  "id": "doc_vivaldi:qca:n1:0",
  "doc_id": "doc_vivaldi",
  "mode": "qca",
  "ngram": 1,
  "question": "What was Antonio Lucio Vivaldi's profession?",
  "index": 0,
  "context": "Antonio Lucio Vivaldi (4 March 1678 - 28 July 1741) was an Italian Baroque composer, virtuoso violinist, teacher and cleric.",
  "answer": "He was an Italian Baroque composer, virtuoso violinist, teacher and cleric."
}
```

### 5–6. Assemble across \(n\)-grams → `ski_qa_asm.jsonl` / `ski_qca_asm.jsonl` / `ski_qc_asm.jsonl`

`qa-asm` / `qca-asm` union pairs from each configured \(n\) into one file (same record shape as `qa` / `qca`). `qc-asm` joins all QC pairs for the doc into one article:

```json
{
  "id": "doc_vivaldi:qc-asm",
  "doc_id": "doc_vivaldi",
  "mode": "qc-asm",
  "ngrams": [1, 2],
  "text": "What were Antonio Lucio Vivaldi's professions? Antonio Lucio Vivaldi ... What is Vivaldi's best-known work? His best-known work is a series of violin concertos known as The Four Seasons. ...",
  "pair_count": 6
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

## Run

From `ski/`, pick a sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (2 short knowledge docs)
python3 run.py --config io_data/config/quick.yaml

# Include provenance fields (model, generated_at, windows)
python3 run.py --config io_data/config/quick.yaml --include-extra-fields

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--include-extra-fields`** — provenance fields in output JSONL
- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Resume: existing record `id` values in the **current** run dir are skipped (fresh run dir each invocation).

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (2 short docs, `ngrams: [1, 2]`, all 7 modes). The paper’s data-generation pipeline scales to full BEIR corpora (NQ / BioASQ / HotpotQA / FiQA) with \(n \in \{1,2,3\}\) and ChatGPT-class synthesis. To approximate that **data-generation** pipeline (not RAG eval or SFT/CPT), do the following.

### 1. Prepare full knowledge documents

Convert each corpus to the seed JSONL schema (`id`, `text`). This repo only ships `documents.jsonl` under `io_data/input_data/`; full BEIR corpora are not included. Upstream loads corpora via BEIR `GenericDataLoader` and filters with qrels / `final_data`.

### 2. Raise windowing and synthesis budgets

Create a new YAML (copy `quick.yaml`) and point `documents` / outputs at the full paths. Paper / upstream settings vs sample defaults:

| Knob | Paper / upstream | Sample `quick.yaml` |
| --- | --- | --- |
| Documents | BEIR NQ / BioASQ / HotpotQA / FiQA | 2 fixtures |
| `ngrams` | 1–3 | `[1, 2]` |
| `ski_modes` | any of 7 | all 7 |
| Question / QA model | ChatGPT-class | `qwen/qwen3.5-flash-02-23` |
| Sentence tokenizer | NLTK punkt | regex splitter |
| Windowing | paper: sliding; upstream: non-overlap | non-overlap (match upstream) |
| `temperature` | Information NOT Available | `0.7` |
| `max_tokens` | Information NOT Available | `1024` |
| `workers` | asyncio batches of 10 | `1` (raise for throughput) |

Increase corpus size and set `ngrams: [1, 2, 3]` until you have enough Ski records for your injection experiments.

### 3. Use paper-scale generators

Point `model` at a strong OpenAI-compatible ChatGPT-class endpoint (local vLLM or OpenRouter). Raise `workers` for throughput over `(doc, ngram)` jobs.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- BEIR dataset download and `final_data` filtering
- RAG retrieval / end-to-end generation (`rag/`)
- Contriever / BM25 indexing and eval tables
- SFT / CPT via LLaMA-Factory (`finetuning/`)
- Exact sliding-window \(n\)-grams from paper Eq. 3 (this code follows upstream non-overlapping strides)

Also known stand-ins vs the paper: regex sentence splitting instead of NLTK punkt; temperature / max_tokens are quick-run defaults (not specified in the paper).
